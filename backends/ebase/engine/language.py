"""BOS-conditioned GPT-2. Independent RSLoRA paths share one frozen transformer."""

import math
import re

import torch
from torch import nn
from tokenizers import ByteLevelBPETokenizer, Tokenizer
from transformers import GPT2Config, GPT2LMHeadModel

from config import MODELS
from .benchmark import AA


class Adapter(nn.Module):
    def __init__(self, n_in, n_out, cfg):
        super().__init__()
        self.a = nn.Linear(n_in, cfg["rank"], bias=False)
        self.b = nn.Linear(cfg["rank"], n_out, bias=False)
        self.dropout = nn.Dropout(cfg["dropout"])
        self.scale = cfg["alpha"] / math.sqrt(cfg["rank"])
        self.reset()

    def reset(self):
        self.a.reset_parameters()
        nn.init.zeros_(self.b.weight)

    def forward(self, x):
        return self.b(self.a(self.dropout(x))) * self.scale


class Split(nn.Module):
    def __init__(self, base, cfg):
        super().__init__()
        self.base = base
        # GPT-2 Conv1D stores weights in (in, out) order.
        dims = (
            (base.in_features, base.out_features) if isinstance(base, nn.Linear) else base.weight.shape
        )
        self.adapters = nn.ModuleDict({k: Adapter(*dims, cfg) for k in ("actor", "critic")})
        self.active = None

    def forward(self, x):
        out = self.base(x)
        return out if self.active is None else out + self.adapters[self.active](x)


def load_gpt(folder, cfg):
    task = cfg["task"]
    conf = GPT2Config.from_json_file(str(folder / "config.json"))
    if cfg["tiny"]:
        conf = GPT2Config(
            vocab_size=conf.vocab_size,
            n_positions=64,
            n_layer=4,
            n_embd=32,
            n_head=4,
            bos_token_id=conf.bos_token_id,
            eos_token_id=conf.eos_token_id,
        )
    model = GPT2LMHeadModel(conf)
    if not cfg["tiny"]:
        path = folder / MODELS[task]["weight"]
        if path.suffix == ".safetensors":
            from safetensors.torch import load_file

            weights = load_file(str(path), device="cpu")
        else:
            weights = torch.load(path, map_location="cpu", weights_only=True)
        # Handle Hugging Face tied output weights and older GPT-2 attention buffers.
        if "transformer.wte.weight" not in weights and "lm_head.weight" in weights:
            weights["transformer.wte.weight"] = weights["lm_head.weight"]
        weights.setdefault("lm_head.weight", weights["transformer.wte.weight"])
        missing, extra = model.load_state_dict(weights, strict=False)
        bad = [k for k in missing + extra if not k.endswith((".attn.bias", ".attn.masked_bias"))]
        if bad:
            raise ValueError(f"Incompatible GPT-2 checkpoint keys: {bad[:8]}")
        model.tie_weights()
    return model.requires_grad_(False).eval()


class PeptideMask:
    """DFA over residue counts 0..50, compiled once for all BPE tokens."""

    def __init__(self, tokenizer, eos, device):
        n = tokenizer.get_vocab_size()
        sizes = torch.full((n,), -1, dtype=torch.long)
        ends = torch.zeros(n, dtype=torch.bool)
        for tid in range(n):
            s = tokenizer.decode([tid], skip_special_tokens=False)
            if tid == eos:
                sizes[tid], ends[tid] = 0, True
            elif s and re.fullmatch("[" + AA + "]*\\n?", s):
                sizes[tid] = len(s.rstrip("\n"))
                ends[tid] = s.endswith("\n")
        total = torch.arange(51)[:, None] + sizes
        allowed = (sizes >= 0) & (total <= 50) & (~ends | (total >= 5))
        if not allowed.any(dim=1).all():
            raise ValueError("Dead state in peptide decoder")
        self.allowed = allowed.to(device)
        self.sizes = sizes.to(device)
        self.ends = ends.to(device)


class Language:
    def __init__(self, folder, cfg):
        self.cfg = cfg
        self.device = torch.device(cfg["device"])
        self.peptide = cfg["task"] == "peptide"
        if self.peptide:
            self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        else:
            self.tokenizer = ByteLevelBPETokenizer(
                str(folder / "vocab.json"), str(folder / "merges.txt")
            )
        self.model = load_gpt(folder, cfg)
        conf = self.model.config
        self.bos, self.eos = conf.bos_token_id, conf.eos_token_id
        self.pad = self.eos if self.peptide else self.tokenizer.token_to_id("<pad>")
        self.limit = conf.n_positions
        if self.tokenizer.get_vocab_size() != conf.vocab_size:
            raise ValueError("Vocabulary size mismatch")
        self.mask = PeptideMask(self.tokenizer, self.eos, self.device) if self.peptide else None
        self.parts = []
        blocks = self.model.transformer.h
        count = max(1, round(len(blocks) * cfg["top_fraction"]))
        for block in list(blocks)[-count:]:
            for target in cfg["targets"]:
                owner, field = target.split(".")
                parent = getattr(block, owner)
                split = Split(getattr(parent, field), cfg)
                setattr(parent, field, split)
                self.parts.append(split)
        self.model.to(self.device).eval()
        self.use(None)

    def adapters(self, name):
        return nn.ModuleList([m.adapters[name] for m in self.parts])

    def use(self, name, train=False):
        for m in self.parts:
            m.active = name
            m.adapters.train(train)

    @staticmethod
    def fmt(x):
        return x

    def padded(self, rows):
        width = max(map(len, rows))
        ids = torch.tensor([r + [self.pad] * (width - len(r)) for r in rows], device=self.device)
        lengths = torch.tensor([len(r) for r in rows], device=self.device)
        mask = torch.arange(width, device=self.device)[None, :] < lengths[:, None]
        return ids, mask

    def embeddings(self, texts):
        # Context applies to the canonical Critic input, not the sampled IPO token path.
        rows = [self.tokenizer.encode(t, add_special_tokens=False).ids[: self.limit] for t in texts]
        bs = self.cfg["embed_batch"]
        output = []
        for j in range(0, len(rows), bs):
            ids, mask = self.padded(rows[j : j + bs])
            h = self.model.transformer(
                input_ids=ids, attention_mask=mask, use_cache=False
            ).last_hidden_state
            output.append((h.float() * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True))
        return torch.cat(output)

    def logp(self, prompt, answers):
        if prompt != "":
            raise ValueError("The only conditioning token is BOS")
        result = []
        bs = self.cfg["actor_batch"]
        for j in range(0, len(answers), bs):
            gold, mask = self.padded(answers[j : j + bs])
            ids = torch.cat([torch.full_like(gold[:, :1], self.bos), gold[:, :-1]], dim=1)
            logits = self.model(input_ids=ids, attention_mask=mask, use_cache=False).logits.float()
            lp = logits.gather(-1, gold.unsqueeze(-1)).squeeze(-1) - logits.logsumexp(-1)
            result.append((lp * mask).sum(1))
        return torch.cat(result)

    @torch.no_grad()
    def draw(self, count):
        self.use("actor")
        token = torch.full((count, 1), self.bos, device=self.device, dtype=torch.long)
        lengths = torch.zeros_like(token[:, 0])
        done = torch.zeros_like(lengths, dtype=torch.bool)
        sizes = torch.zeros_like(lengths)
        cache, emitted = None, []
        max_tokens = 50 if self.peptide else self.limit - 1
        smoke_ids = None
        if self.cfg["tiny"] and not self.peptide:
            # Only the offline random-model smoke test uses a reduced alphabet.
            smoke_ids = torch.tensor(
                [self.tokenizer.token_to_id(c) for c in "CNOS"] + [self.eos], device=self.device
            )
            max_tokens = 12
        for _ in range(max_tokens):
            h = self.model.transformer(input_ids=token, past_key_values=cache, use_cache=True)
            cache = h.past_key_values
            logits = self.model.lm_head(h.last_hidden_state[:, -1]).float()
            if self.peptide:
                logits.masked_fill_(~self.mask.allowed[lengths], -torch.inf)
            elif smoke_ids is not None:
                logits = logits[:, smoke_ids]
            choice = torch.multinomial((logits / self.cfg["temperature"]).softmax(-1), 1)[:, 0]
            if smoke_ids is not None:
                choice = smoke_ids[choice]
            emitted.append(choice)
            sizes += (~done).long()
            if self.peptide:
                lengths += self.mask.sizes[choice] * (~done)
                done |= self.mask.ends[choice] | (lengths == 50)
            else:
                done |= choice == self.eos
            if done.all():
                break
            token = choice.masked_fill(done, self.pad)[:, None]
        batch = []
        for row, n in zip(torch.stack(emitted, 1).tolist(), sizes.tolist()):
            ids = row[:n]
            body = ids[:-1] if ids[-1] == self.eos else ids
            text = self.tokenizer.decode(body, skip_special_tokens=False)
            batch.append((text.removesuffix("\n") if self.peptide else text, ids))
        return batch

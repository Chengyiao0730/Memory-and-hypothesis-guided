"""One frozen Qwen2/Qwen3, two independent RSLoRA adapters, frozen-trunk caching, and constrained decoding."""

from collections import OrderedDict
import math
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen2Config, Qwen2ForCausalLM
import config


class TinyTokenizer:
    """ASCII byte-level tokenizer for offline CPU smoke tests only."""

    pad_token_id = 0
    eos_token_id = 10  # '\n'

    def encode(self, s, **kwargs):
        return list(s.encode("utf-8"))

    def decode(self, ids, **kwargs):
        return bytes(i for i in ids if 0 <= i < 256).decode("utf-8", errors="ignore")


class Adapter(nn.Module):
    def __init__(self, base, cfg):
        super().__init__()
        r = cfg["rank"]
        self.a = nn.Linear(base.in_features, r, bias=False, device=base.weight.device)
        self.b = nn.Linear(r, base.out_features, bias=False, device=base.weight.device)
        self.dropout = nn.Dropout(cfg["dropout"])
        self.scale = cfg["alpha"] / math.sqrt(r)
        self.reset()

    def reset(self):
        self.a.reset_parameters()
        nn.init.zeros_(self.b.weight)

    def forward(self, x):
        return self.b(self.a(self.dropout(x).float()) * self.scale)


class SplitLinear(nn.Module):
    def __init__(self, base, cfg):
        super().__init__()
        self.base = base
        self.active = None
        self.parts = nn.ModuleDict({k: Adapter(base, cfg) for k in ("actor", "critic")})

    def forward(self, x):
        z = self.base(x)
        if self.active:
            z = z + self.parts[self.active](x).to(z.dtype)
        return z


def _auto_vram_profile(device, cfg):
    """Select safe micro-batch sizes & checkpointing based on available GPU VRAM."""
    if cfg["tiny"] or device.type != "cuda":
        return cfg["embed_batch"], cfg["actor_batch"], False
    gb = torch.cuda.get_device_properties(device).total_memory / (1024**3)
    if gb >= 42.0:
        emb, act, force_ck = 128, 16, False
    elif gb >= 30.0:
        emb, act, force_ck = 32, 4, True
    else:
        emb, act, force_ck = 8, 1, True
    if config.EMBED_BS_OVERRIDE is not None:
        emb = config.EMBED_BS_OVERRIDE
    if config.ACTOR_BS_OVERRIDE is not None:
        act = config.ACTOR_BS_OVERRIDE
    if config.FORCE_ACTOR_CHECKPOINT is not None:
        force_ck = config.FORCE_ACTOR_CHECKPOINT
    return emb, act, force_ck


class Language:
    def __init__(self, cfg, task):
        self.cfg, self.task = cfg, task
        self.aligned = cfg.get("aligned", {})
        self.same = task.oracle.same
        self.fmt = task.oracle.fmt
        self.device = torch.device(cfg["device"])
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        tiny = cfg["tiny"]
        if tiny:
            self.tokenizer = TinyTokenizer()
            self.model = Qwen2ForCausalLM(
                Qwen2Config(
                    vocab_size=256,
                    hidden_size=32,
                    intermediate_size=64,
                    num_hidden_layers=4,
                    num_attention_heads=4,
                    num_key_value_heads=2,
                    max_position_embeddings=8192,
                    bos_token_id=1,
                    eos_token_id=2,
                    pad_token_id=0,
                )
            ).to(self.device)
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(cfg["model"], local_files_only=True)
            self.model = AutoModelForCausalLM.from_pretrained(
                cfg["model"],
                local_files_only=True,
                use_safetensors=True,
                torch_dtype=torch.bfloat16,
                attn_implementation="sdpa",
            ).to(self.device)
        self.pad = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0
        self.model.requires_grad_(False)
        self.model.eval()
        self.parts = []
        layers = self.model.model.layers
        count = max(1, round(len(layers) * cfg["lora"]["top_fraction"]))
        for layer in layers[-count:]:
            for name in cfg["lora"]["targets"]:
                owner = layer.self_attn if hasattr(layer.self_attn, name) else layer.mlp
                module = SplitLinear(getattr(owner, name), cfg["lora"])
                setattr(owner, name, module)
                self.parts.append(module)
        self._all_layers = layers
        self._bot_layers = nn.ModuleList(list(layers[:-count]))
        self._top_layers = nn.ModuleList(list(layers[-count:]))
        self._orig_norm = self.model.model.norm
        self._id_norm = nn.Identity()
        self._embed_cache = OrderedDict()
        self._logp_cache = OrderedDict()
        self.last_batches = []
        self.embed_bs, self.actor_bs, self.force_actor_ck = _auto_vram_profile(self.device, cfg)
        self.grammar = task.make_grammar(self)
        self.use(None)

    def adapters(self, name):
        return nn.ModuleList([m.parts[name] for m in self.parts])

    def use(self, name, train=False):
        for m in self.parts:
            m.active = name
            m.parts.train(train)

    def format_prompt(self, raw_prompt):
        """Format a task prompt as system/user messages when chat mode is enabled."""
        if self.cfg["tiny"] or not self.aligned.get("chat", True):
            return raw_prompt
        if "<|im_start|>" in raw_prompt:
            return raw_prompt
        system, separator, rest = raw_prompt.rpartition("Suggest a candidate.")
        if not separator or rest.strip():
            return raw_prompt
        if not getattr(self.tokenizer, "chat_template", None):
            raise ValueError("The local tokenizer has no chat template.")
        messages = [
            {"role": "system", "content": system.strip()},
            {"role": "user", "content": separator},
        ]
        template_options = {} if self.task.name in {"peptide", "drd2"} else {"enable_thinking": False}
        return self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, **template_options
        )

    def encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def tensor(self, values):
        return torch.tensor(values, device=self.device, dtype=torch.long)

    def _catechol_temperatures(self, attempt, base_t):
        if self.aligned.get("fixed_temp", False):
            return base_t, base_t
        if attempt <= 2:
            return base_t, base_t
        if attempt <= 14:
            solv_t = base_t * (1 + 0.05 * max(0, attempt - 6))
            cont_t = base_t * (1 + 0.20 * (attempt - 2))
            return solv_t, cont_t
        scale = base_t * (1.2 ** max(0, attempt - 20))
        solv_t = scale * (1.4 + 0.35 * (attempt - 14))
        cont_t = scale * (3.4 + 0.45 * (attempt - 14))
        return solv_t, cont_t

    def _temperature(self, attempt, base_t):
        if self.aligned.get("fixed_temp", False):
            return base_t
        if attempt <= 2:
            return base_t
        if attempt <= 14:
            return base_t * (1.0 + 0.15 * (attempt - 2))
        return base_t * (2.8 + 0.35 * (attempt - 14)) * (1.15 ** max(0, attempt - 20))

    @torch.no_grad()
    def _generate_drd2_retry(self, prompt, count, exclude, retry_cfg):
        self.use("actor")
        parts = list(self.adapters("actor"))
        if not parts or any(not hasattr(m, "scale") for m in parts):
            raise RuntimeError("Expected RSLoRA Adapter.scale in engine/language.py.")
        original = [m.scale for m in parts]
        schedule = retry_cfg["schedule"]
        points, answers, batches = [], [], []
        self.last_batches = batches
        draws = valid = reduced = 0
        temp = float(self.cfg["temperature"])
        limit = int(self.cfg["max_draw_attempts"])
        oracle = self.task.oracle
        blocked = list(exclude)
        for attempt in range(limit):
            if retry_cfg.get("unscaled"):
                temp = self._temperature(attempt, self.cfg["temperature"])
            mult = next(x for start, x in reversed(schedule) if attempt >= start)
            try:
                for m, s in zip(parts, original):
                    m.scale = s * mult
                batch = self.grammar.draw(self, prompt, count, temp, attempt)
            finally:
                for m, s in zip(parts, original):
                    m.scale = s
            n = getattr(
                self.grammar, "last_sampled", count if attempt == 0 else min(max(count * 2, 16), 32)
            )
            draws += n
            valid += len(batch)
            info = dict(t=temp, raw=[x for x, _ in batch], sampled=n, actor_scale=mult, accepted=0)
            info.update(getattr(self.grammar, "last_stats", {}))
            batches.append(info)
            for x, ids in batch:
                if any(self.same(x, prev) for prev in blocked) or not oracle.legal(x):
                    continue
                points.append(x)
                answers.append(ids)
                blocked.append(x)
                info["accepted"] += 1
                reduced += int(mult < 1.0)
                if len(points) == count:
                    if not self.cfg["tiny"]:
                        print(
                            f"[DRD2 draw] need={count} sampled={draws} valid={valid} "
                            f"accepted={count} reduced={reduced} min_scale={mult:g}",
                            flush=True,
                        )
                    return points, answers, draws
            if not self.cfg["tiny"] and attempt in (3, 9, 19, 39):
                print(
                    f"[DRD2 retry] batch={attempt + 1} sampled={draws} valid={valid} "
                    f"accepted={len(points)}/{count} scale={mult:g}",
                    flush=True,
                )
        raise RuntimeError(
            f"DRD2: {len(points)}/{count} new valid SMILES after {limit} batches, "
            f"sampled={draws}, valid={valid}. No replacements or score calls made."
        )

    @torch.no_grad()
    def generate(self, prompt, count, exclude):
        """Return candidates, matching answer tokens and the number of draws."""
        if self.task.name == "drd2":
            retry = self.cfg.get("drd2_retry") or {"schedule": [[0, 1.0]], "unscaled": True}
            return self._generate_drd2_retry(prompt, count, exclude, retry)

        self.use("actor")
        base_t = self.cfg["temperature"]
        if hasattr(self.grammar, "draw_excluding"):
            # The finite-table trie enforces exclusions while sampling.
            points, answers = self.grammar.draw_excluding(self, prompt, count, exclude, base_t)
            self.last_batches = [dict(t=base_t, raw=points)]
            return points, answers, len(points)

        self.last_batches = []
        points, answers = [], []
        blocked = list(exclude)
        draws = 0
        for attempt in range(max(self.cfg["max_draw_attempts"], 64)):
            if self.task.name == "catechol":
                solv_t, cont_t = self._catechol_temperatures(attempt, base_t)
                batch = self.grammar.draw(self, prompt, count, solv_t, cont_t)
                self.last_batches.append({"ts": solv_t, "tc": cont_t, "raw": [x for x, _ in batch]})
                draws += len(batch)
            else:
                temp = self._temperature(attempt, base_t)
                batch = self.grammar.draw(self, prompt, count, temp, attempt)
                self.last_batches.append({"t": temp, "raw": [x for x, _ in batch]})
                draws += count
            for x, ids in batch:
                if any(self.same(x, y) for y in blocked):
                    continue
                points.append(x)
                answers.append(ids)
                blocked.append(x)
                if len(points) == count:
                    return points, answers, draws
        raise RuntimeError(
            f"Could not obtain enough novel valid {self.task.name} samples ({len(points)}/{count})."
        )

    def padded(self, rows):
        width = max(map(len, rows))
        ids = self.tensor([r + [self.pad] * (width - len(r)) for r in rows])
        mask = (
            torch.arange(width, device=self.device)[None, :] < self.tensor([len(r) for r in rows])[:, None]
        )
        return ids, mask

    @torch.no_grad()
    def _run_bottom(self, ids, mask):
        self.model.model.layers = self._bot_layers
        self.model.model.norm = self._id_norm
        try:
            return self.model.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
        finally:
            self.model.model.layers = self._all_layers
            self.model.model.norm = self._orig_norm

    def _run_top(self, hidden, mask):
        self.model.model.layers = self._top_layers
        try:
            return self.model.model(
                inputs_embeds=hidden, attention_mask=mask, use_cache=False
            ).last_hidden_state
        finally:
            self.model.model.layers = self._all_layers

    def _cached_bottom(self, rows, cache, max_items, chunk_size):
        missing, seen = [], set()
        for r in rows:
            k = tuple(r)
            if k not in cache and k not in seen:
                missing.append(r)
                seen.add(k)
        if missing:
            for j in range(0, len(missing), chunk_size):
                chunk = missing[j : j + chunk_size]
                ids, mask = self.padded(chunk)
                h = self._run_bottom(ids, mask)
                for row, row_h in zip(chunk, h):
                    k = tuple(row)
                    cache[k] = row_h[: len(row)].detach().clone()
                    cache.move_to_end(k)
        out = []
        for r in rows:
            k = tuple(r)
            cache.move_to_end(k)
            out.append(cache[k])
        limit = max(max_items, len(rows))
        while len(cache) > limit:
            cache.popitem(last=False)
        return out

    def _padded_hidden(self, seqs):
        width = max(s.shape[0] for s in seqs)
        dim = seqs[0].shape[-1]
        h = seqs[0].new_zeros((len(seqs), width, dim))
        lens = []
        for i, s in enumerate(seqs):
            n = s.shape[0]
            h[i, :n] = s
            lens.append(n)
        mask = torch.arange(width, device=self.device)[None, :] < self.tensor(lens)[:, None]
        return h, mask

    def _batch_map_hidden(self, seqs, fn, size):
        result = []
        for j in range(0, len(seqs), size):
            h_in, mask = self._padded_hidden(seqs[j : j + size])
            if torch.is_grad_enabled() and not self.cfg["tiny"] and len(seqs) > size:
                v = checkpoint(fn, h_in, mask, use_reentrant=False, preserve_rng_state=True)
            else:
                v = fn(h_in, mask)
            result.append(v)
        return torch.cat(result)

    def embeddings(self, texts):
        rows = [self.encode(t) for t in texts]
        bs = self.embed_bs
        cached = self._cached_bottom(rows, self._embed_cache, max_items=512, chunk_size=bs)

        def pool(h_in, mask):
            h = self._run_top(h_in, mask)
            return (h.float() * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)

        return self._batch_map_hidden(cached, pool, bs)

    def logp(self, prompt, answers):
        prefix = self.encode(prompt)
        first = len(prefix)
        full_rows = [prefix + ids for ids in answers]
        in_rows = [r[:-1] for r in full_rows]
        gold_rows = [r[first:] for r in full_rows]
        bs = self.actor_bs
        cached = self._cached_bottom(in_rows, self._logp_cache, max_items=16, chunk_size=bs)

        def score(h_in, mask_in, gold_chunk):
            h = self._run_top(h_in, mask_in)
            h = h[:, first - 1 :, :]
            logits = self.model.lm_head(h).float()
            width = h.shape[1]
            gold = self.tensor([g + [self.pad] * (width - len(g)) for g in gold_chunk])
            gold_mask = mask_in[:, first - 1 :]
            token_lp = logits.gather(-1, gold.unsqueeze(-1)).squeeze(-1) - logits.logsumexp(-1)
            return (token_lp * gold_mask).sum(1)

        result = []
        use_ck = (
            torch.is_grad_enabled() and not self.cfg["tiny"] and (self.force_actor_ck or len(cached) > bs)
        )
        for j in range(0, len(cached), bs):
            h_in, mask_in = self._padded_hidden(cached[j : j + bs])
            gold_chunk = gold_rows[j : j + bs]
            if use_ck:

                def fn(h_t, m_t, _g=gold_chunk):
                    return score(h_t, m_t, _g)

                v = checkpoint(fn, h_in, mask_in, use_reentrant=False, preserve_rng_state=True)
            else:
                v = score(h_in, mask_in, gold_chunk)
            result.append(v)
        return torch.cat(result)

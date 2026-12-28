"""Constrained SMILES-character decoding + RDKit canonicalization filter for Qwen2.5-7B."""

from collections import Counter
from .syntax import Prefix
import torch
import torch.nn.functional as F
from .benchmark import SMILES_CHARS, MIN_LEN

MAX_TOKENS = 80
MAX_CHARS = 100


class SmilesGrammar:
    """Sample structurally plausible tokens and validate complete strings with RDKit."""

    def __init__(self, lm, oracle):
        self.oracle = oracle
        self.rules = oracle.domain
        self.last_stats = {}
        self.last_sampled = 0
        tok = lm.tokenizer
        self.nl_id = lm.encode("\n")[-1]
        if lm.cfg["tiny"]:
            # Simple smoke alphabet so random tiny model emits balanced legal strings quickly
            smoke_chars = "CN1"
            smi_tokens = [(ord(c), c) for c in smoke_chars]
        else:
            vocab_size = lm.model.config.vocab_size
            smi_tokens = []
            for tid in range(vocab_size):
                s = tok.decode([tid], skip_special_tokens=False)
                if s and len(s) <= 8 and s.isascii() and all(ch in SMILES_CHARS for ch in s):
                    smi_tokens.append((tid, s))
        if not smi_tokens:
            raise RuntimeError("No valid SMILES tokens found in tokenizer vocabulary")
        self.token_ids = [tid for tid, _ in smi_tokens] + [self.nl_id]
        self.token_strs = [s for _, s in smi_tokens] + ["\n"]
        self.token_lens = [len(s) for _, s in smi_tokens] + [0]
        self.nl_pos = len(self.token_ids) - 1
        self._id_tensor = lm.tensor(self.token_ids)

    def _pick(self, state, size, ranked, last_step):
        for pos in ranked:
            if pos == self.nl_pos:
                if size >= MIN_LEN and state.complete(self.rules):
                    return pos, state
                continue
            if last_step:
                continue
            room = self.rules["max_chars"] - size - self.token_lens[pos]
            nxt = state.advance(self.token_strs[pos], self.rules, room)
            if nxt is not None:
                return pos, nxt
        return None

    @torch.no_grad()
    def draw(self, lm, prompt, count, temperature, attempt=0):
        draw_n = count if attempt == 0 else min(max(count * 2, 16), 32)
        self.last_sampled = draw_n
        ids = lm.tensor([lm.encode(prompt)])
        cache = None
        seqs = [""] * draw_n
        answers = [[] for _ in range(draw_n)]
        states = [Prefix() for _ in range(draw_n)]
        active = set(range(draw_n))
        ended = set()
        h = lm.model.lm_head
        w_sub = h.weight[self._id_tensor]
        b_sub = h.bias[self._id_tensor] if h.bias is not None else None
        for step in range(self.rules["max_tokens"]):
            out = lm.model.model(input_ids=ids, use_cache=True, past_key_values=cache)
            cache = out.past_key_values
            last = out.last_hidden_state[:, -1, :]
            if step == 0 and draw_n > 1:
                cache.batch_repeat_interleave(draw_n)
                last = last.expand(draw_n, -1)
            logits = F.linear(last, w_sub, b_sub).float()
            # Gumbel-max: first feasible token in this ranking has exactly the masked
            # categorical law. Inspect only the top few first; there is NO top-k cutoff.
            rank = logits / temperature - torch.empty_like(logits).exponential_().log_()
            k = min(16, len(self.token_ids))
            top = rank.topk(k, dim=1).indices.tolist()
            choices = [self.nl_pos] * draw_n
            last_step = step + 1 == self.rules["max_tokens"]
            missed = []
            for i in sorted(active):
                if last_step or len(seqs[i]) == self.rules["max_chars"]:
                    # Only a legal terminating newline can fit. Discard incomplete rows.
                    picked = self._pick(states[i], len(seqs[i]), [self.nl_pos], True)
                else:
                    picked = self._pick(states[i], len(seqs[i]), top[i], False)
                    if picked is None and k < len(self.token_ids):
                        missed.append(i)
                        continue
                if picked is None:
                    active.remove(i)
                else:
                    choices[i], states[i] = picked
            if missed:
                full = rank[missed].argsort(dim=1, descending=True).tolist()
                for i, order in zip(missed, full):
                    picked = self._pick(states[i], len(seqs[i]), order, False)
                    if picked is None:
                        active.remove(i)
                    else:
                        choices[i], states[i] = picked
            for i in sorted(active):
                pos = choices[i]
                answers[i].append(self.token_ids[pos])
                if pos == self.nl_pos:
                    active.remove(i)
                    ended.add(i)
                else:
                    seqs[i] += self.token_strs[pos]
            if not active:
                break
            ids = lm.tensor([[self.token_ids[pos]] for pos in choices])
        valid, rejected = [], Counter()
        # Ordered, including after retry: first valid novel remains first.
        for i in sorted(ended):
            can = self.oracle.canonicalize(seqs[i], rejected=rejected)
            if can is not None:
                valid.append((can, answers[i]))
        self.last_stats = dict(
            terminated=len(ended),
            unfinished=draw_n - len(ended),
            parse_rejected=len(ended) - len(valid) - sum(rejected.values()),
            domain_rejected=dict(rejected),
        )
        return valid

"""Constrained decoding for Catechol: outlines_core regex FSM (0/1/2 decimals) + smoke trie fallback."""
import re
import torch
from .benchmark import RANGES, legal


def number_regex(lo, hi):
    """允许区间 [lo, hi] 内的合法整数、一位小数与两位小数（对齐原论文 Appendix F.3）。"""
    lo_i, hi_i = int(lo), int(hi)
    integers = "|".join(map(str, range(lo_i, hi_i)))
    return rf"(?:(?:{integers})(?:\.[0-9]{{1,2}})?|{hi_i}(?:\.0{{1,2}})?)"


class OutlinesCatecholGrammar:
    """基于 outlines_core 的正则有限状态机约束解码器（支持 0/1/2 位小数，适用于 E0..E9 全部组）。"""
    def __init__(self, tokenizer, space, bounds=RANGES):
        try:
            from outlines_core import Index, Vocabulary
        except ImportError as exc:
            raise RuntimeError(
                "USE_OUTLINES_DECODER=True requires outlines_core. "
                "Install outlines_core or set USE_OUTLINES_DECODER = False in config.py."
            ) from exc
        self.tok = tokenizer
        self.space = space
        self.bounds = bounds
        fields = ["(?:" + "|".join(map(re.escape, group)) + ")" for group in space]
        fields += [number_regex(lo, hi) for lo, hi in bounds]
        regex = "; ".join(fields) + r"\n"
        self.pattern = re.compile(regex)
        vocabulary = {}
        self.parts = {}
        special_ids = set(tokenizer.all_special_ids)
        for token, idx in tokenizer.get_vocab().items():
            if idx in special_ids:
                continue
            text = token.replace("\u0120", " ").replace("\u010a", "\n")
            if text and all(ch == "\n" or " " <= ch <= "~" for ch in text):
                vocabulary.setdefault(text, []).append(idx)
                self.parts[idx] = text
        vocab = Vocabulary(tokenizer.eos_token_id, vocabulary)
        self.index = Index(regex, vocab)
        self.allowed = {}

    def parse(self, ids):
        text = self.tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        if not self.pattern.fullmatch(text):
            raise ValueError(f"Invalid generated text: {text!r}")
        a, b, fraction, residence, temperature = text.rstrip("\n").split("; ")
        x = (a, b, float(fraction), float(residence), float(temperature))
        if not legal(x, self.space, self.bounds):
            raise ValueError(f"Invalid generated candidate: {x}")
        return x

    @torch.no_grad()
    def draw(self, lm, prompt, count, temperature, cont_temp=None):
        fsm = self.index
        states = [fsm.get_initial_state()] * count
        answers = [[] for _ in range(count)]
        delimiters = [0] * count
        ids = lm.tensor([lm.encode(prompt)])
        cache = None
        ct = temperature if cont_temp is None else cont_temp
        for _ in range(192):
            out = lm.model.model(input_ids=ids, use_cache=True, past_key_values=cache)
            cache = out.past_key_values
            last = out.last_hidden_state[:, -1, :]
            if last.shape[0] == 1 and count > 1:
                cache.batch_repeat_interleave(count)
                last = last.expand(count, -1)
            logits = lm.model.lm_head(last).float()
            options = []
            for state in states:
                if state is None:
                    options.append([lm.pad])
                    continue
                if state not in self.allowed:
                    self.allowed[state] = sorted(fsm.get_allowed_tokens(state))
                options.append(self.allowed[state])
            width = max(map(len, options))
            choices = lm.tensor([row + [-1] * (width - len(row)) for row in options])
            scores = logits.gather(1, choices.clamp_min(0)).masked_fill(choices < 0, -torch.inf)
            temps = scores.new_tensor([temperature if c < 2 else ct for c in delimiters])
            probs = (scores / temps[:, None]).softmax(dim=1)
            ids = choices.gather(1, torch.multinomial(probs, 1))
            for i, token in enumerate(ids.flatten().tolist()):
                if states[i] is None:
                    continue
                answers[i].append(token)
                delimiters[i] += self.parts[token].count(";")
                state = fsm.get_next_state(states[i], token)
                if state is None:
                    raise RuntimeError("Invalid FSM transition.")
                states[i] = None if fsm.is_final_state(state) else state
            if all(state is None for state in states):
                return [(self.parse(answer), answer) for answer in answers]
        raise RuntimeError("Constrained generation did not terminate.")


class TrieCatecholGrammar:
    """Fallback fixed-2-decimal prefix trie (used for smoke tests or when USE_OUTLINES_DECODER=False)."""
    def __init__(self, space, encode):
        self.roots = []
        self.limit = 0
        numbers = [tuple(v / 100 for v in range(round(lo * 100), round(hi * 100) + 1)) for lo, hi in RANGES]
        for j, values in enumerate([*space, *numbers]):
            root = {}
            self.roots.append(root)
            longest = 0
            for value in values:
                word = value if j < 2 else f'{value:.2f}'
                ids = encode((' ' if j else '') + word + (';' if j < 4 else '\n'))
                longest = max(longest, len(ids))
                node = root
                for token in ids:
                    node = node.setdefault(token, {})
                if node:
                    raise ValueError('Ambiguous field tokenization')
                node[None] = value
            self.limit += longest

    def draw(self, lm, prompt, count, temperature, cont_temp=None):
        fields = [[] for _ in range(count)]
        answers = [[] for _ in range(count)]
        nodes = [self.roots[0]] * count
        ids = lm.tensor([lm.encode(prompt)])
        cache = None
        ct = temperature if cont_temp is None else cont_temp
        for _ in range(self.limit):
            out = lm.model.model(input_ids=ids, use_cache=True, past_key_values=cache)
            cache = out.past_key_values
            last = out.last_hidden_state[:, -1, :]
            if last.shape[0] == 1 and count > 1:
                cache.batch_repeat_interleave(count)
                last = last.expand(count, -1)
            logits = lm.model.lm_head(last).float()
            allowed = [list(node) if node is not None else [lm.pad] for node in nodes]
            n = max(map(len, allowed))
            options = lm.tensor([row + [-1] * (n - len(row)) for row in allowed])
            masked = logits.gather(1, options.clamp_min(0)).masked_fill(options < 0, -torch.inf)
            temps = torch.tensor([[temperature if len(f) < 2 else ct] for f in fields],
                                 device=lm.device, dtype=masked.dtype)
            probs = torch.softmax(masked / temps, dim=1)
            ids = options.gather(1, torch.multinomial(probs, 1))
            for i, t in enumerate(ids.view(-1).tolist()):
                if nodes[i] is None:
                    continue
                answers[i].append(t)
                child = nodes[i][t]
                if None in child:
                    fields[i].append(child[None])
                    j = len(fields[i])
                    nodes[i] = self.roots[j] if j < 5 else None
                else:
                    nodes[i] = child
            if all(n is None for n in nodes):
                return [(tuple(f), a) for f, a in zip(fields, answers)]
        raise RuntimeError('Grammar did not terminate')

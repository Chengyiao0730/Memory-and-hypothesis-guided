"""Batched conditional sampling without replacement from an X-only prefix tree."""

from collections import Counter
import torch
import torch.nn.functional as F


class FiniteGrammar:
    def __init__(self, lm, codes):
        self.codes = codes
        alphabet = sorted(set("".join(codes)))
        token = {c: lm.encode(c) for c in alphabet}
        if any(len(ids) != 1 for ids in token.values()) or len(
            set(ids[0] for ids in token.values())
        ) != len(token):
            raise ValueError("Tokenizer needs distinct single tokens for the code alphabet")
        self.ids = [token[c][0] for c in alphabet]
        self.lookup = {c: i for i, c in enumerate(alphabet)}
        self.device_ids = lm.tensor(self.ids)
        self.newline = lm.encode("\n")
        self.children, self.counts, self.leaf = {}, {}, {}
        # Collapse forced suffixes to a leaf once the complete configuration is known.
        todo = [("", list(range(len(codes))))]
        while todo:
            prefix, idx = todo.pop()
            self.counts[prefix] = len(idx)
            if len(idx) == 1:
                self.leaf[prefix] = idx[0]
                continue
            groups = {}
            for i in idx:
                c = codes[i][len(prefix)]
                groups.setdefault(c, []).append(i)
            self.children[prefix] = [(self.lookup[c], c) for c in sorted(groups)]
            todo.extend((prefix + c, v) for c, v in groups.items())

    @torch.no_grad()
    def draw_excluding(self, lm, prompt, count, exclude, temperature):
        blocked = set(exclude)
        if count > len(self.codes) - len(blocked):
            raise ValueError("Insufficient unobserved configurations")
        used = Counter()
        for i in blocked:
            pref = ""
            for c in self.codes[i]:
                pref += c
                used[pref] += 1
                if pref in self.leaf:
                    break
        prefixes = [""] * count
        ids = lm.tensor([lm.encode(prompt)])
        cache = None
        head = lm.model.lm_head
        w = head.weight[self.device_ids]
        b = None if head.bias is None else head.bias[self.device_ids]
        while any(p not in self.leaf for p in prefixes):
            out = lm.model.model(input_ids=ids, past_key_values=cache, use_cache=True)
            last = out.last_hidden_state[:, -1, :]
            cache = out.past_key_values
            if last.shape[0] == 1 and count > 1:
                cache.batch_repeat_interleave(count)
                last = last.expand(count, -1)
            logits = F.linear(last, w, b).float() / temperature
            # Gumbel-max on allowed tokens. Siblings reserve capacity in generation order.
            ranks = (logits - torch.empty_like(logits).exponential_().log()).cpu().tolist()
            next_ids = []
            for j, p in enumerate(prefixes):
                if p in self.leaf:
                    next_ids.append(lm.pad)
                    continue
                choices = [
                    (ranks[j][k], k, c) for k, c in self.children[p] if used[p + c] < self.counts[p + c]
                ]
                if not choices:
                    raise RuntimeError("Prefix capacity invariant failed")
                _, k, c = max(choices)
                prefixes[j] = p + c
                used[p + c] += 1
                next_ids.append(self.ids[k])
            ids = lm.tensor(next_ids)[:, None]
        points = [self.leaf[p] for p in prefixes]
        # The rest of each code is forced with probability one. Include it in IPO teacher forcing.
        answers = [[self.ids[self.lookup[c]] for c in self.codes[i]] + self.newline for i in points]
        return points, answers

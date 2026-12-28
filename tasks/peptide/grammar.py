"""Constrained decoding for Peptide-AMP: [ACDEFGHIKLMNPQRSTVWY]{5,50}\\n over Qwen2 tokenizer."""

import re
import torch
import torch.nn.functional as F
from .benchmark import AA_SET, AMINO_ACIDS, MIN_LEN, MAX_LEN, legal


class OutlinesPeptideGrammar:
    """Paper-aligned outlines_core regex FSM decoder for [ACDEFGHIKLMNPQRSTVWY]{5,50}\\n."""

    def __init__(self, lm):
        try:
            from outlines_core import Index, Vocabulary
        except ImportError as exc:
            raise RuntimeError(
                "USE_OUTLINES_DECODER=True requires outlines_core. "
                "Install outlines_core or set USE_OUTLINES_DECODER = False in config.py."
            ) from exc
        tok = lm.tokenizer
        self.tok = tok
        regex = rf"[{AMINO_ACIDS}]{{{MIN_LEN},{MAX_LEN}}}\n"
        self.pattern = re.compile(regex)
        vocabulary = {}
        special_ids = set(tok.all_special_ids)
        for token, idx in tok.get_vocab().items():
            if idx in special_ids:
                continue
            text = token.replace("\u0120", " ").replace("\u010a", "\n")
            if text and all(ch == "\n" or " " <= ch <= "~" for ch in text):
                vocabulary.setdefault(text, []).append(idx)
        vocab = Vocabulary(tok.eos_token_id, vocabulary)
        self.index = Index(regex, vocab)
        self.allowed = {}

    @torch.no_grad()
    def draw(self, lm, prompt, count, temperature, attempt=0):
        fsm = self.index
        states = [fsm.get_initial_state()] * count
        answers = [[] for _ in range(count)]
        ids = lm.tensor([lm.encode(prompt)])
        cache = None
        for _ in range(MAX_LEN + 4):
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
            probs = (scores / temperature).softmax(dim=1)
            ids = choices.gather(1, torch.multinomial(probs, 1))
            for i, token in enumerate(ids.flatten().tolist()):
                if states[i] is None:
                    continue
                answers[i].append(token)
                state = fsm.get_next_state(states[i], token)
                if state is None:
                    raise RuntimeError("Invalid FSM transition.")
                states[i] = None if fsm.is_final_state(state) else state
            if all(state is None for state in states):
                out_pairs = []
                for ans in answers:
                    text = self.tok.decode(
                        ans, skip_special_tokens=False, clean_up_tokenization_spaces=False
                    )
                    seq = text.rstrip("\n")
                    if legal(seq):
                        out_pairs.append((seq, ans))
                return out_pairs
        raise RuntimeError("OutlinesPeptideGrammar did not terminate.")


class PeptideGrammar:
    """Fast token-level constrained decoder slicing lm_head to valid amino-acid tokens only (smoke/fallback)."""

    def __init__(self, lm):
        tok = lm.tokenizer
        self.nl_id = lm.encode("\n")[-1]
        if lm.cfg["tiny"]:
            aa_tokens = [(ord(c), c) for c in AMINO_ACIDS]
        else:
            vocab_size = lm.model.config.vocab_size
            aa_tokens = []
            # Fast scan over vocabulary for pure uppercase amino-acid tokens (1..8 chars).
            for tid in range(vocab_size):
                s = tok.decode([tid], skip_special_tokens=False)
                if s and len(s) <= 8 and s.isascii() and all(ch in AA_SET for ch in s):
                    aa_tokens.append((tid, s))
        if not aa_tokens:
            raise RuntimeError("No valid amino-acid tokens found in tokenizer vocabulary")
        self.token_ids = [tid for tid, _ in aa_tokens] + [self.nl_id]
        self.token_strs = [s for _, s in aa_tokens] + ["\n"]
        self.token_lens = [len(s) for _, s in aa_tokens] + [0]
        self.nl_pos = len(self.token_ids) - 1
        self._id_tensor = lm.tensor(self.token_ids)
        self._len_tensor = lm.tensor(self.token_lens)

    def draw(self, lm, prompt, count, temperature, attempt=0):
        ids = lm.tensor([lm.encode(prompt)])
        cache = None
        seqs = ["" for _ in range(count)]
        answers = [[] for _ in range(count)]
        done = [False] * count
        w_sub = lm.model.lm_head.weight[self._id_tensor]
        b_sub = lm.model.lm_head.bias[self._id_tensor] if lm.model.lm_head.bias is not None else None
        for _ in range(MAX_LEN + 2):
            out = lm.model.model(input_ids=ids, use_cache=True, past_key_values=cache)
            cache = out.past_key_values
            last = out.last_hidden_state[:, -1, :]
            if last.shape[0] == 1 and count > 1:
                cache.batch_repeat_interleave(count)
                last = last.expand(count, -1)
            logits = F.linear(last, w_sub, b_sub).float()
            cur_lens = lm.tensor([len(s) for s in seqs])[:, None]
            # Allowed AA tokens must not exceed MAX_LEN; newline allowed once len >= MIN_LEN.
            allowed = (cur_lens + self._len_tensor[None, :]) <= MAX_LEN
            allowed[:, self.nl_pos] = cur_lens[:, 0] >= MIN_LEN
            # Force termination at MAX_LEN or once already finished.
            for i in range(count):
                if done[i] or len(seqs[i]) >= MAX_LEN:
                    allowed[i, :] = False
                    allowed[i, self.nl_pos] = True
            masked = logits.masked_fill(~allowed, -torch.inf)
            probs = torch.softmax(masked / temperature, dim=1)
            choice = torch.multinomial(probs, 1).view(-1)
            next_ids = self._id_tensor[choice]
            ids = next_ids[:, None]
            for i, pos in enumerate(choice.tolist()):
                if done[i]:
                    continue
                answers[i].append(self.token_ids[pos])
                if pos == self.nl_pos:
                    done[i] = True
                else:
                    seqs[i] += self.token_strs[pos]
            if all(done):
                break
        return [(s, a) for s, a in zip(seqs, answers) if legal(s)]

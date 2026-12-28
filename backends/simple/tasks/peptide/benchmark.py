"""Peptide-AMP closed-form oracle (GGOLLuM Appendix F.1, p.216) and cold-start library."""
import csv
from dataclasses import dataclass
import hashlib
import math
import numpy as np

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
AA_SET = set(AMINO_ACIDS)
MIN_LEN = 5
MAX_LEN = 50


@dataclass(frozen=True)
class Observation:
    id: int
    x: str
    y: float
    source: str
    step: int


def legal(seq):
    return isinstance(seq, str) and MIN_LEN <= len(seq) <= MAX_LEN and all(c in AA_SET for c in seq)


def same(a, b):
    return a == b


def fmt(x):
    return str(x)


def _smoke_amp_score(seq):
    """Lightweight deterministic proxy used ONLY in PRESET='smoke' if `peptides` is not installed."""
    n = max(1, len(seq))
    pos = sum(c in "KR" for c in seq)
    neg = sum(c in "DE" for c in seq)
    hydro = sum(c in "AILMFWV" for c in seq) / n
    ch = min(1.0, max(0.0, (pos - neg) / 5.0))
    hm = (hydro / (hydro + 0.5))
    st = max(0.0, 1.0 - sum(c in "PS" for c in seq) / n)
    bm = min(1.0, (pos + sum(c in "WY" for c in seq)) / (n + 2.0))
    return float(0.35 * hm + 0.30 * ch + 0.20 * st + 0.15 * bm)


def _real_amp_score(seq, peptides_mod):
    """Exact composite AMP score from GGOLLuM Appendix F.1 (p.216)."""
    p = peptides_mod.Peptide(seq)
    h = max(0.0, float(p.hydrophobic_moment()))
    hm = h / (h + 0.5)
    q = float(p.charge(pH=7.4))
    ch = min(1.0, max(0.0, q / 5.0))
    ii = float(p.instability_index())
    st = max(0.0, 1.0 - ii / 80.0)
    b = float(p.boman())
    bm = (b / (b + 2.0)) if b > 0.0 else 0.0
    return float(0.35 * hm + 0.30 * ch + 0.20 * st + 0.15 * bm)


class Oracle:
    Observation = Observation

    def __init__(self, ref_path, tiny=False):
        self.ref_path = ref_path
        self.data_sha256 = hashlib.sha256(ref_path.read_bytes()).hexdigest()
        self.tiny = tiny
        try:
            import peptides as _peptides
            self._peptides = _peptides
        except ImportError as exc:
            if not tiny:
                raise ImportError(
                    "Peptide-AMP requires the `peptides` package. Install it with: pip install peptides"
                ) from exc
            self._peptides = None
        self._cache = {}
        with ref_path.open(encoding="utf-8-sig", newline="") as f:
            seqs = [r["sequence"].strip().upper() for r in csv.DictReader(f)]
        seqs = list(dict.fromkeys(s for s in seqs if legal(s)))
        scored = [(s, self._eval_one(s)) for s in seqs]
        med = float(np.median([y for _, y in scored]))
        self.initial = [(s, y) for s, y in scored if y <= med]
        if len(self.initial) < 10:
            raise ValueError("Peptide reference library has fewer than 10 below-median sequences.")

    def legal(self, x):
        return legal(x)

    def same(self, a, b):
        return same(a, b)

    def deserialize_x(self, raw):
        return raw

    def load_observation(self, d):
        return Observation(**d)

    def fmt(self, x):
        return fmt(x)

    def _eval_one(self, seq):
        if seq not in self._cache:
            if self._peptides is not None:
                y = _real_amp_score(seq, self._peptides)
            else:
                y = _smoke_amp_score(seq)
            self._cache[seq] = y if math.isfinite(y) else 0.0
        return self._cache[seq]

    def cold(self, seed, count):
        rng = np.random.default_rng(seed)
        out = []
        src = "peptides" if self._peptides is not None else "smoke_proxy"
        for i in rng.permutation(len(self.initial)):
            x, y = self.initial[i]
            if not any(same(x, o.x) for o in out):
                out.append(Observation(len(out), x, y, src, 0))
            if len(out) == count:
                return out
        raise ValueError("Not enough distinct cold-start peptides")

    def score(self, points):
        if not all(legal(x) for x in points):
            raise ValueError("Invalid peptide sequence outside [ACDEFGHIKLMNPQRSTVWY]{5,50}")
        src = "peptides" if self._peptides is not None else "smoke_proxy"
        return [(self._eval_one(x), src) for x in points]

    def observe(self, x, step, length):
        y, source = self.score([x])[0]
        return Observation(length, x, y, source, step)

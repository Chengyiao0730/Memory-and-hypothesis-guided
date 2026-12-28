"""SMILES-DRD2 oracle (TDC / Olivecrona SVM, GGOLLuM Appendix F.1 p.215) and FDA cold-start library."""

import csv
from dataclasses import dataclass
import hashlib
import math
import pickle
import warnings
import numpy as np

SMILES_CHARS = set("CNOSPFBIcnosplrH()[]=#@+-/\\0123456789")
MIN_LEN = 4
MAX_LEN = 120


@dataclass(frozen=True)
class Observation:
    id: int
    x: str
    y: float
    source: str
    step: int


def _load_rdkit():
    try:
        from rdkit import Chem, RDLogger
        from rdkit.Chem import AllChem, Descriptors, DataStructs

        RDLogger.DisableLog("rdApp.*")
        return Chem, AllChem, Descriptors, DataStructs
    except ImportError:
        return None


def _fingerprints_from_mol(mol, AllChem):
    """Exact TDC / Olivecrona ECFP6 count fingerprint folded modulo 2048."""
    fp = AllChem.GetMorganFingerprint(mol, 3, useCounts=True, useFeatures=True)
    size = 2048
    nfp = np.zeros((1, size), np.int32)
    for idx, v in fp.GetNonzeroElements().items():
        nfp[0, idx % size] += int(v)
    return nfp


def _smoke_drd2_score(smi):
    """Deterministic lightweight proxy used ONLY in PRESET='smoke' if `rdkit` is not installed."""
    n = max(1, len(smi))
    nitro = smi.count("N") + smi.count("n")
    rings = sum(c.isdigit() for c in smi) / 2.0
    arom = sum(c in "cnos" for c in smi) / n
    hal = smi.count("F") + smi.count("Cl")
    val = (
        0.25 * min(1.0, nitro / 3.0)
        + 0.30 * min(1.0, rings / 3.0)
        + 0.25 * arom
        + 0.20 * min(1.0, hal / 2.0)
    )
    return float(min(1.0, max(0.0, val)))


def domain_error(mol, rules):
    """Return the first failing input condition. No score, fingerprints or candidate history."""
    if not rules["min_heavy"] <= mol.GetNumHeavyAtoms() <= rules["max_heavy"]:
        return "heavy_atoms"
    if mol.GetRingInfo().NumRings() < rules["min_rings"]:
        return "rings"
    # The non-ring carbon subgraph is a forest. A path may continue across a branch.
    carbons = {a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 6 and not a.IsInRing()}
    limit = rules["exclude_chain_at"]
    if len(carbons) >= limit:

        def long_path(node, previous, depth):
            if depth >= limit:
                return True
            return any(
                j != previous and j in carbons and long_path(j, node, depth + 1)
                for j in (a.GetIdx() for a in mol.GetAtomWithIdx(node).GetNeighbors())
            )

        if any(long_path(i, -1, 1) for i in carbons):
            return "chain"
    return None


class Oracle:
    Observation = Observation

    def __init__(self, ref_path, model_path, tiny=False, domain=None):
        from config import DRD2_DOMAIN

        self.domain = dict(domain or DRD2_DOMAIN)
        self.ref_path = ref_path
        self.model_path = model_path
        self.data_sha256 = hashlib.sha256(ref_path.read_bytes()).hexdigest()
        self.tiny = tiny
        rd = _load_rdkit()
        if rd is None:
            if not tiny:
                raise ImportError("SMILES-DRD2 requires `rdkit`. Install it with: pip install rdkit")
            self.Chem = self.AllChem = self.Descriptors = self.DataStructs = None
            self.model = None
        else:
            self.Chem, self.AllChem, self.Descriptors, self.DataStructs = rd
            if not model_path.is_file():
                raise FileNotFoundError(f"Missing TDC DRD2 model at {model_path}")
            model_bytes = model_path.read_bytes()
            if (
                hashlib.sha256(model_bytes).hexdigest()
                != "ef1f00e47d5e4670a45b0a4178db3c41b2e1aa9dad7113ac9d0f58e3f9d67532"
            ):
                raise ValueError("DRD2 oracle SHA256 mismatch. Restore the original data file.")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self.model = pickle.loads(model_bytes)
        self._cache = {}
        self._fp_cache = {}
        with ref_path.open(encoding="utf-8-sig", newline="") as f:
            raw_smiles = [r["smiles"].strip() for r in csv.DictReader(f)]
        valid = []
        seen = set()
        for s in raw_smiles:
            # Only NEW proposals are subject to domain v2. Do not reshuffle the reference set.
            can = self.canonicalize_reference(s)
            if can and can not in seen:
                seen.add(can)
                valid.append(can)
        scored = [(s, self._eval_one(s)) for s in valid]
        med = float(np.median([y for _, y in scored]))
        self.initial = [(s, y) for s, y in scored if y <= med]
        if len(self.initial) < 10:
            raise ValueError("DRD2 reference library has fewer than 10 below-median molecules.")

    def canonicalize_reference(self, smi):
        return self._parse(smi, candidate=False)

    def canonicalize(self, smi, rejected=None):
        return self._parse(smi, candidate=True, rejected=rejected)

    def _parse(self, smi, candidate, rejected=None):
        if not isinstance(smi, str):
            return None
        smi = smi.strip()
        if not (MIN_LEN <= len(smi) <= MAX_LEN) or "." in smi or any(c not in SMILES_CHARS for c in smi):
            return None
        if self.Chem is None:
            # Smoke-only lightweight parenthesis balance check
            if smi.count("(") != smi.count(")") or smi.count("[") != smi.count("]"):
                return None
            return smi
        mol = self.Chem.MolFromSmiles(smi)
        if mol is None:
            return None
        try:
            self.Chem.SanitizeMol(mol)
        except Exception:
            return None
        can = self.Chem.MolToSmiles(mol, canonical=True)
        # Enforce bounds & character set on the canonical form too so canonicalize() is strictly idempotent.
        if (
            not can
            or "." in can
            or not (MIN_LEN <= len(can) <= MAX_LEN)
            or any(c not in SMILES_CHARS for c in can)
        ):
            return None
        if candidate:
            reason = domain_error(mol, self.domain)
            if reason:
                if rejected is not None:
                    rejected[reason] += 1
                return None
        return can

    def legal(self, x):
        return self.canonicalize(x) is not None

    def same(self, a, b):
        return a == b

    def deserialize_x(self, raw):
        return raw

    def load_observation(self, d):
        return Observation(**d)

    def fmt(self, x):
        return str(x)

    def morgan_bit_fp(self, smi):
        if self.Chem is None:
            return None
        if smi not in self._fp_cache:
            mol = self.Chem.MolFromSmiles(smi)
            self._fp_cache[smi] = (
                self.AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048) if mol else None
            )
        return self._fp_cache[smi]

    def tanimoto_distance(self, a, b):
        if self.Chem is None:
            sa, sb = set(a), set(b)
            return 1.0 - len(sa & sb) / max(1, len(sa | sb))
        fa, fb = self.morgan_bit_fp(a), self.morgan_bit_fp(b)
        if fa is None or fb is None:
            return 1.0
        return 1.0 - float(self.DataStructs.TanimotoSimilarity(fa, fb))

    def descriptors(self, smi):
        """Input-only chemical descriptors (never touches the DRD2 SVM oracle)."""
        if self.Chem is None:
            return dict(
                mw=len(smi) * 12.0,
                rings=smi.count("1") // 2,
                arom=sum(c in "cnos" for c in smi),
                n_atoms=smi.count("N") + smi.count("n"),
                logp=0.0,
            )
        mol = self.Chem.MolFromSmiles(smi)
        if mol is None:
            return dict(mw=0.0, rings=0, arom=0, n_atoms=0, logp=0.0)
        return dict(
            mw=float(self.Descriptors.MolWt(mol)),
            rings=int(self.Descriptors.RingCount(mol)),
            arom=int(self.Descriptors.NumAromaticRings(mol)),
            n_atoms=sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() == 7),
            logp=float(self.Descriptors.MolLogP(mol)),
        )

    def _eval_one(self, can):
        if can not in self._cache:
            if self.model is None:
                y = _smoke_drd2_score(can)
            else:
                mol = self.Chem.MolFromSmiles(can)
                if mol is None:
                    y = 0.0
                else:
                    fp = _fingerprints_from_mol(mol, self.AllChem)
                    y = float(self.model.predict_proba(fp)[0, 1])
            self._cache[can] = y if math.isfinite(y) else 0.0
        return self._cache[can]

    def cold(self, seed, count):
        rng = np.random.default_rng(seed)
        out = []
        src = "tdc_drd2" if self.model is not None else "smoke_proxy"
        for i in rng.permutation(len(self.initial)):
            x, y = self.initial[i]
            if not any(self.same(x, o.x) for o in out):
                out.append(Observation(len(out), x, y, src, 0))
            if len(out) == count:
                return out
        raise ValueError("Not enough distinct cold-start molecules")

    def score(self, points):
        src = "tdc_drd2" if self.model is not None else "smoke_proxy"
        out = []
        for x in points:
            can = self.canonicalize(x)
            if can is None:
                raise ValueError(f"Invalid SMILES candidate: {x!r}")
            out.append((self._eval_one(can), src))
        return out

    def observe(self, x, step, length):
        can = self.canonicalize(x)
        if can is None:
            raise ValueError(f"Invalid SMILES candidate: {x!r}")
        y, source = self.score([can])[0]
        return Observation(length, can, y, source, step)

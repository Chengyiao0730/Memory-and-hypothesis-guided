"""Offline task oracles. Only observe() returns a fresh label to optimization."""

import csv
import math
import pickle
import re
from dataclasses import dataclass
import numpy as np
from config import ROOT, SVM_SHA256
from .files import sha, read

AA = "ACDEFGHIKLMNPQRSTVWY"


@dataclass(frozen=True)
class Observation:
    id: int
    x: str
    y: float
    source: str
    step: int


class Benchmark:
    def __init__(self, task):
        self.task = task
        data = ROOT.parents[1] / "data"
        reference = data / f"{task}_reference.csv"
        self.hashes = {reference.name: sha(reference)}
        if task == "peptide":
            import peptides

            self.Peptide = peptides.Peptide
            self.source = "peptides"
            column = "sequence"
        else:
            from rdkit import Chem, RDLogger
            from rdkit.Chem import AllChem

            RDLogger.DisableLog("rdApp.*")
            self.chem, self.allchem = Chem, AllChem
            self.parser = Chem.SmilesParserParams()
            self.parser.parseName = False
            self.source = "tdc_drd2"
            column = "smiles"
            svm = data / "drd2_current.pkl"
            if sha(svm) != SVM_SHA256:
                raise ValueError("Unexpected DRD2 SVM checksum")
            self.hashes[svm.name] = SVM_SHA256
            with svm.open("rb") as f:
                self.clf = pickle.load(f)
            if list(self.clf.classes_) != [0, 1]:
                raise ValueError("Unexpected DRD2 class order")
        self.cache = {}
        with reference.open(encoding="utf-8-sig", newline="") as f:
            raw = [r[column].strip() for r in csv.DictReader(f)]
        refs = list(dict.fromkeys(x for s in raw if (x := self.canonical(s)) is not None))
        ys = self.score(refs)
        if task == "drd2":
            # The pickle was trained with an older scikit-learn. Check all 170 known
            # scores against the prior implementation, never use the fixture as labels.
            fixture = data / "drd2_reference_checks.json"
            expected = read(fixture)
            self.hashes[fixture.name] = sha(fixture)
            if len(expected) != len(ys) or not np.allclose(ys, expected, rtol=1e-6, atol=1e-8):
                raise ValueError(
                    "DRD2 reference scores changed. Check scikit-learn, RDKit and data files."
                )
        self.median = float(np.median(ys))
        self.initial = [(x, y) for x, y in zip(refs, ys) if y <= self.median]
        self.stats = dict(
            raw=len(raw), valid_unique=len(refs), eligible=len(self.initial), median=self.median
        )

    def canonical(self, text):
        if not text:
            return None
        if self.task == "peptide":
            return text if re.fullmatch("[" + AA + "]{5,50}", text) else None
        if not text.strip() or "\x00" in text:
            return None
        try:
            mol = self.chem.MolFromSmiles(text.strip(), self.parser)
            if mol is not None and mol.GetNumAtoms():
                return self.chem.MolToSmiles(mol, canonical=True) or None
        except (RuntimeError, ValueError, OverflowError):
            pass
        return None

    def _amp(self, x):
        p = self.Peptide(x)
        h = max(0.0, float(p.hydrophobic_moment()))
        q = float(p.charge(pH=7.4))
        ii = float(p.instability_index())
        b = float(p.boman())
        return (
            0.35 * (h / (h + 0.5))
            + 0.30 * min(1.0, max(0.0, q / 5.0))
            + 0.20 * max(0.0, 1.0 - ii / 80.0)
            + 0.15 * (b / (b + 2.0) if b > 0 else 0.0)
        )

    def _drd2(self, xs):
        fp = np.zeros((len(xs), 2048), dtype=np.int32)
        for i, x in enumerate(xs):
            mol = self.chem.MolFromSmiles(x)
            counts = self.allchem.GetMorganFingerprint(mol, 3, useCounts=True, useFeatures=True)
            for key, v in counts.GetNonzeroElements().items():
                fp[i, key % 2048] += int(v)
        return self.clf.predict_proba(fp)[:, 1]

    def score(self, xs):
        # Called for the cold-start library, one online observation, or post-run reporting.
        missing = list(dict.fromkeys(x for x in xs if x is not None and x not in self.cache))
        for i in range(0, len(missing), 128):
            batch = missing[i : i + 128]
            values = [self._amp(x) for x in batch] if self.task == "peptide" else self._drd2(batch)
            for x, y in zip(batch, values):
                if not math.isfinite(y):
                    raise ValueError("Non-finite objective for valid point")
                self.cache[x] = float(y)
        return [self.cache[x] if x is not None else None for x in xs]

    def cold(self, seed, n):
        if n > len(self.initial):
            raise ValueError("Insufficient cold-start points")
        order = np.random.default_rng(seed).permutation(len(self.initial))[:n]
        return [Observation(i, *self.initial[k], self.source, 0) for i, k in enumerate(order)]

    def observe(self, x, step, n):
        if not x or self.canonical(x) != x:
            raise ValueError("Selected point must be valid and canonical")
        return Observation(n, x, self.score([x])[0], self.source, step)

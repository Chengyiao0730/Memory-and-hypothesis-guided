"""Finite domains with semantic representations and X-only causal prefix codes.
The decoder, Critic feature view, and Planner never access objective scores of unobserved rows.
"""
import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from statistics import fmean
from types import SimpleNamespace
import numpy as np

ROOT = Path(__file__).resolve().parents[3] / 'data'
HPO = ('svm', 'xgboost')
TITLES = dict(
    svm='HPO-B 5891 / 9889 · SVM',
    xgboost='HPO-B 6767 / 31 · XGBoost',
    hplc='HPLC · replicate mean',
    suzuki='Suzuki–Miyaura · yield',
)

# Standard chemical nomenclature matching the exact SMILES strings in data/suzuki.csv
# (pure chemical identity lookup, independent of reaction yields).
_SUZUKI_NAMES = {
    # Reactant 1 (6-substituted quinoline derivatives)
    'B1(OC(C(O1)(C)C)(C)C)C2=CC3=C(C=C2)N=CC=C3.O': 'quinolin-6-yl-Bpin',
    'C1=C(Br)C=CC2=NC=CC=C12.CCC1=CC(=CC=C1)CC': '6-bromoquinoline',
    'C1=C(Cl)C=CC2=NC=CC=C12.CCC1=CC(=CC=C1)CC': '6-chloroquinoline',
    'C1=C(I)C=CC2=NC=CC=C12.CCC1=CC(=CC=C1)CC': '6-iodoquinoline',
    'C1C(B(O)O)=CC=C2N=CC=CC=12.Cl.O': 'quinolin-6-yl-B(OH)2·HCl',
    'C1C2C(=NC=CC=2)C=CC=1OS(C(F)(F)F)(=O)=O.CCC1=CC(=CC=C1)CC': 'quinolin-6-yl-OTf',
    '[B-](C1=CC2=C(C=C1)N=CC=C2)(F)(F)F.[K+].O': 'quinolin-6-yl-BF3K',
    # Reactant 2 (3-methyl-1-(THP)-indazol-5-yl derivatives)
    'CC1=CC=C2C(C=NN2C3OCCCC3)=C1B(O)O': 'indazol-5-yl-B(OH)2',
    'CC1=CC=C2C(C=NN2C3OCCCC3)=C1B4OC(C)(C)C(C)(C)O4': 'indazol-5-yl-Bpin',
    'CC1=CC=C2C(C=NN2C3OCCCC3)=C1Br': '5-bromoindazole',
    'CC1=CC=C2C(C=NN2C3OCCCC3)=C1[B-](F)(F)F.[K+]': 'indazol-5-yl-BF3K',
    # Catalyst
    'CC(=O)O~CC(=O)O~[Pd]': 'Pd(OAc)2',
    # Ligands
    '': 'none',
    'C1(CCCCC1)P(C2CCCCC2)C3CCCCC3': 'PCy3',
    'C1=CC=C(C=C1)P([C-]2C=CC=C2)C3=CC=CC=C3.C1=CC=C(C=C1)P([C-]2C=CC=C2)C3=CC=CC=C3.[Fe+2]': 'dppf',
    'CC(C)(C)P(C(C)(C)C)C(C)(C)C': 'P(t-Bu)3',
    'CC(C)(C)P(C1=CC=C(C=C1)N(C)C)C(C)(C)C': 'AmPhos',
    'CC(C)(C)P(C1=CC=C[CH]1)C(C)(C)C.CC(C)(C)P(C1=CC=C[CH]1)C(C)(C)C.[Fe]': 'dtbpf',
    'CC1=CC=CC=C1P(C2=CC=CC=C2C)C3=CC=CC=C3C': 'P(o-Tol)3',
    'CCCCP(C12CC3CC(C1)CC(C3)C2)C45CC6CC(C4)CC(C6)C5': 'cataCXium-A',
    'COc1cccc(c1c2ccccc2P(C3CCCCC3)C4CCCCC4)OC': 'SPhos',
    'O6c1c(cccc1P(c2ccccc2)c3ccccc3)C(c7cccc(P(c4ccccc4)c5ccccc5)c67)(C)C': 'Xantphos',
    'P(c2ccccc2c1c(cc(cc1C(C)C)C(C)C)C(C)C)(C3CCCCC3)C4CCCCC4': 'XPhos',
    'c3c(P(c1ccccc1)c2ccccc2)cccc3': 'PPh3',
    # Bases
    'CCN(CC)CC': 'Et3N',
    '[F-].[Cs+]': 'CsF',
    '[K+].[K+].[K+].[O-]P([O-])([O-])=O': 'K3PO4',
    '[K+].[OH-]': 'KOH',
    '[Li+].[O-]C(C)(C)C': 'LiOtBu',
    '[Na+].OC([O-])=O': 'NaHCO3',
    '[OH-].[Na+]': 'NaOH',
    # Solvents
    'C1CCOC1.O': 'THF/H2O',
    'CC#N.O': 'MeCN/H2O',
    'CN(C)C=O.O': 'DMF/H2O',
    'CO.O': 'MeOH/H2O',
}

_HPLC_UNITS = (
    ('sample_loop', 'mL'),
    ('additional_volume', 'mL'),
    ('tubing_volume', 'mL'),
    ('sample_flow', 'mL/min'),
    ('push_speed', 'Hz'),
    ('wait_time', 's'),
)


@dataclass(frozen=True)
class Observation:
    id: int
    x: int
    y: float
    source: str
    step: int


def _chem_name(smiles):
    if not smiles:
        return 'none'
    return _SUZUKI_NAMES.get(smiles, smiles)


def _auto_scale(values, active_mask=None):
    """Monotonic X-only scaling to [0, 1]. Uses log transform for heavily right-skewed positive columns."""
    v = np.asarray(values, dtype=float)
    mask = np.ones(len(v), dtype=bool) if active_mask is None else np.asarray(active_mask, dtype=bool)
    act = v[mask]
    if len(act) == 0 or np.ptp(act) <= 0:
        return np.zeros_like(v), False
    lo, hi = float(act.min()), float(act.max())
    med_pos = (float(np.median(act)) - lo) / max(hi - lo, 1e-12)
    is_log = (lo >= 0.0) and (med_pos < 0.15)
    out = np.zeros_like(v)
    if is_log:
        pos = act[act > 0]
        eps = float(pos.min()) * 0.5 if (lo == 0.0 and len(pos) > 0) else 0.0
        t = np.log(np.maximum(act + eps, 1e-15))
        tlo, thi = float(t.min()), float(t.max())
        out[mask] = (t - tlo) / max(thi - tlo, 1e-12)
    else:
        out[mask] = (act - lo) / max(hi - lo, 1e-12)
    return np.clip(out, 0.0, 1.0), is_log


def _disambiguate(keys, tie_keys):
    groups = {}
    for i, k in enumerate(keys):
        groups.setdefault(k, []).append(i)
    codes = keys.copy()
    for k, ids in groups.items():
        if len(ids) > 1:
            width = len(str(len(ids) - 1))
            for j, i in enumerate(sorted(ids, key=lambda idx: tie_keys[idx])):
                codes[i] = k + str(j).zfill(width)
    if len(set(codes)) != len(keys):
        raise ValueError('Feature codes must be unique')
    return codes


class Domain:
    def __init__(self, name, X, fields, levels):
        self.name, self.fields, self.levels = name, fields, levels
        self.X = X
        span = np.ptp(X, axis=0)
        self.z = (X - X.min(0)) / np.where(span > 0, span, 1)
        self.fidx = {c: i for i, c in enumerate(fields)}
        self.is_categorical = bool(levels)
        self.cat_X = None
        self.active_z = None
        self.active_mask = None
        self.active_names = []
        self.log_cols = set()
        self.regime = np.zeros(len(X), dtype=np.int64)
        self.legend = ''

        if name == 'suzuki':
            self._init_suzuki()
        elif name == 'hplc':
            self._init_hplc()
        elif name == 'svm':
            self._init_svm()
        elif name == 'xgboost':
            self._init_xgboost()
        else:
            raise ValueError(f'Unsupported finite domain: {name}')

        # Verify prefix-free property for Trie uniqueness.
        ordered = sorted(self.codes)
        for a, b in zip(ordered, ordered[1:]):
            if b.startswith(a):
                raise ValueError(f'Non prefix-free codes: {a!r} vs {b!r}')

    def _init_suzuki(self):
        # Varying columns: R1(0), R2(1), Ligand(3), Base(4), Solvent(5); Catalyst(2) is fixed.
        self._active_cols = [0, 1, 3, 4, 5]
        self.active_names = ['reactant_1', 'reactant_2', 'ligand', 'base', 'solvent']
        self.cat_X = self.X[:, self._active_cols].astype(np.int64)
        self.regime = self.cat_X[:, 0] * len(self.levels[1]) + self.cat_X[:, 1]
        alphabet = '0123456789AB'
        self.codes = [''.join(alphabet[int(r[c])] for c in self._active_cols) for r in self.X]
        if len(set(self.codes)) != len(self.X):
            raise ValueError('Suzuki feature codes must be unique')
        # Compact chemical symbol legend (pure chemical names from SMILES, zero label info).
        lines = []
        role_labels = ['R1(pos1)', 'R2(pos2)', 'Ligand(pos3)', 'Base(pos4)', 'Solvent(pos5)']
        for role, col in zip(role_labels, self._active_cols):
            items = [f'{alphabet[idx]}={_chem_name(smi)}' for idx, smi in enumerate(self.levels[col])]
            lines.append(f'{role}: ' + ', '.join(items))
        self.legend = '\n'.join(lines)
        self.scheme = (
            'Encode 5 symbols in order [R1][R2][Ligand][Base][Solvent] (catalyst is fixed Pd(OAc)2):\n'
            + self.legend
        )

    def _init_hplc(self):
        self.active_names = list(self.fields)
        cols, log_cols = [], set()
        for j, name in enumerate(self.fields):
            s, is_log = _auto_scale(self.X[:, j])
            cols.append(s)
            if is_log:
                log_cols.add(name)
        self.active_z = np.column_stack(cols)
        self.active_mask = np.ones_like(self.active_z)
        self.log_cols = log_cols
        q = np.rint(99 * self.active_z).astype(int)
        raw = [''.join(f'{v:02d}' for v in row) for row in q.tolist()]
        self.codes = _disambiguate(raw, [tuple(r) for r in self.X])
        self.scheme = (
            'Encode 6 controls in natural physical order with 2 digits each (00=min to 99=max): '
            '[sample_loop(2)][additional_volume(2)][tubing_volume(2)][sample_flow(2)][push_speed(2)][wait_time(2)].'
        )

    def _init_svm(self):
        # Decode kernel regime: kernel.ohe._INVALID == 1 corresponds to RBF (gamma active, degree inactive).
        fidx = self.fidx
        is_lin = self.X[:, fidx['kernel.ohe._linear']] > 0.5
        is_poly = self.X[:, fidx['kernel.ohe._polynomial']] > 0.5
        is_rbf = ~(is_lin | is_poly)
        self._svm_kernel = np.where(is_lin, 'linear', np.where(is_poly, 'polynomial', 'rbf'))
        self.regime = np.where(is_rbf, 0, np.where(is_lin, 1, 2)).astype(np.int64)

        gam_act = self.X[:, fidx['gamma.na']] < 0.5
        deg_act = self.X[:, fidx['degree.na']] < 0.5
        cost_s, cost_log = _auto_scale(self.X[:, fidx['cost']])
        gam_s, gam_log = _auto_scale(self.X[:, fidx['gamma']], gam_act)
        deg_s, deg_log = _auto_scale(self.X[:, fidx['degree']], deg_act)
        if cost_log:
            self.log_cols.add('cost')
        if gam_log:
            self.log_cols.add('gamma')
        if deg_log:
            self.log_cols.add('degree')

        # Active kernel/numeric matrix (6 clean dims, masked where inactive).
        self.active_names = ['is_rbf', 'is_linear', 'is_polynomial', 'cost', 'gamma', 'degree']
        self.active_z = np.column_stack([
            is_rbf.astype(float), is_lin.astype(float), is_poly.astype(float),
            cost_s, gam_s, deg_s,
        ])
        self.active_mask = np.column_stack([
            np.ones(len(self.X)), np.ones(len(self.X)), np.ones(len(self.X)),
            np.ones(len(self.X)), gam_act.astype(float), deg_act.astype(float),
        ])

        # Causal grouped code: [R|L|P] + active 2-digit log/linear bins + tie suffix.
        qc = np.rint(99 * cost_s).astype(int)
        qg = np.rint(99 * gam_s).astype(int)
        qd = np.rint(99 * deg_s).astype(int)
        raw = []
        for i in range(len(self.X)):
            k = self._svm_kernel[i]
            if k == 'linear':
                raw.append(f'L{qc[i]:02d}')
            elif k == 'polynomial':
                raw.append(f'P{qc[i]:02d}{qd[i]:02d}')
            else:
                raw.append(f'R{qc[i]:02d}{qg[i]:02d}')
        self.codes = _disambiguate(raw, [tuple(r) for r in self.X])
        self.scheme = (
            'Causal SVM code: first letter selects kernel (R=rbf, L=linear, P=polynomial), '
            'followed by 2-digit bins (00=low to 99=high, log-scaled for cost/gamma): '
            'R[cost(2)][gamma(2)], L[cost(2)], P[cost(2)][degree(2)] (+ numeric tie suffix if needed).'
        )

    def _init_xgboost(self):
        # Decode booster regime: booster.ohe._INVALID == 1 corresponds to gbtree; exclude hardware column nthread.
        fidx = self.fidx
        is_lin = self.X[:, fidx['booster.ohe._gblinear']] > 0.5
        is_tree = ~is_lin
        self._xgb_booster = np.where(is_lin, 'gblinear', 'gbtree')
        self.regime = np.where(is_tree, 0, 1).astype(np.int64)

        shared = ['eta', 'nrounds', 'subsample', 'lambda', 'alpha']
        tree_cols = ['max_depth', 'min_child_weight', 'colsample_bytree', 'colsample_bylevel']
        scaled = {}
        masks = {}
        for c in shared + tree_cols:
            na_col = c + '.na'
            act = (self.X[:, fidx[na_col]] < 0.5) if na_col in fidx else np.ones(len(self.X), dtype=bool)
            if c in tree_cols:
                act = act & is_tree
            s, is_log = _auto_scale(self.X[:, fidx[c]], act)
            scaled[c] = s
            masks[c] = act.astype(float)
            if is_log:
                self.log_cols.add(c)

        # 10 clean active dimensions (no nthread, no redundant .na flags).
        self.active_names = ['is_gbtree'] + shared + tree_cols
        self.active_z = np.column_stack([is_tree.astype(float)] + [scaled[c] for c in shared + tree_cols])
        self.active_mask = np.column_stack([np.ones(len(self.X))] + [masks[c] for c in shared + tree_cols])

        # Causal grouped code: [T=gbtree | L=gblinear] + active 2-digit bins (omitting nthread & inactive tree cols).
        q = {c: np.rint(99 * scaled[c]).astype(int) for c in shared + tree_cols}
        raw = []
        for i in range(len(self.X)):
            if is_lin[i]:
                raw.append('L' + ''.join(f'{q[c][i]:02d}' for c in shared))
            else:
                raw.append('T' + ''.join(f'{q[c][i]:02d}' for c in shared + tree_cols))
        self.codes = _disambiguate(raw, [tuple(r) for r in self.X])
        self.scheme = (
            'Causal XGBoost code: first letter selects booster (T=gbtree, L=gblinear), '
            'followed by 2-digit bins (00=low to 99=high, log-scaled for eta/lambda/alpha/min_child_weight): '
            'L[eta][nrounds][subsample][lambda][alpha] (11 chars) or '
            'T[eta][nrounds][subsample][lambda][alpha][max_depth][min_child_weight][colsample_bytree][colsample_bylevel] (19 chars).'
        )

    def _clean_params(self, i):
        """Return semantically clean active parameters dict (no _INVALID, no .na=1 placeholders, no nthread)."""
        if self.name == 'hplc':
            return {f: float(self.X[i, j]) for j, f in enumerate(self.fields)}
        if self.name == 'suzuki':
            out = {}
            names = ['reactant_1', 'reactant_2', 'catalyst', 'ligand', 'base', 'solvent']
            for j, label in enumerate(names):
                smi = self.levels[j][int(self.X[i, j])]
                cname = _chem_name(smi)
                out[label] = f'{cname} ({smi})' if smi else 'none'
            return out
        if self.name == 'svm':
            fidx = self.fidx
            out = {'kernel': str(self._svm_kernel[i]), 'cost': float(self.X[i, fidx['cost']])}
            if self.X[i, fidx['gamma.na']] < 0.5:
                out['gamma'] = float(self.X[i, fidx['gamma']])
            if self.X[i, fidx['degree.na']] < 0.5:
                out['degree'] = float(self.X[i, fidx['degree']])
            return out
        # xgboost
        fidx = self.fidx
        booster = str(self._xgb_booster[i])
        out = {'booster': booster}
        cols = ['eta', 'nrounds', 'subsample', 'lambda', 'alpha']
        if booster == 'gbtree':
            cols = cols + ['max_depth', 'min_child_weight', 'colsample_bytree', 'colsample_bylevel']
        for c in cols:
            na_col = c + '.na'
            if na_col in fidx and self.X[i, fidx[na_col]] >= 0.5:
                continue
            out[c] = float(self.X[i, fidx[c]])
        return out

    def fmt(self, i):
        """Rich domain-grounded natural-language description for the LLM Deep-Kernel Critic."""
        if self.name == 'hplc':
            parts = [f'{col}={float(self.X[i, j]):.5g} {unit}'
                     for j, (col, unit) in enumerate(_HPLC_UNITS)]
            return 'HPLC Injection Setup: ' + ', '.join(parts) + '.'
        if self.name == 'suzuki':
            p = self._clean_params(i)
            return (
                f"Suzuki-Miyaura Reaction: reactant_1={p['reactant_1']}; "
                f"reactant_2={p['reactant_2']}; catalyst={p['catalyst']}; "
                f"ligand={p['ligand']}; base={p['base']}; solvent={p['solvent']}."
            )
        if self.name == 'svm':
            p = self._clean_params(i)
            parts = [f"kernel={p['kernel']}"] + [f'{k}={v:.5g}' for k, v in p.items() if k != 'kernel']
            return 'SVM Configuration: ' + ', '.join(parts) + '.'
        p = self._clean_params(i)
        parts = [f"booster={p['booster']}"] + [f'{k}={v:.5g}' for k, v in p.items() if k != 'booster']
        return 'XGBoost Configuration: ' + ', '.join(parts) + '.'

    def actor_summary(self, i):
        """Compact, readable summary combining causal code and clean active parameters for Actor prompts."""
        code = self.codes[i]
        if self.name == 'suzuki':
            r1 = _chem_name(self.levels[0][int(self.X[i, 0])])
            r2 = _chem_name(self.levels[1][int(self.X[i, 1])])
            lig = _chem_name(self.levels[3][int(self.X[i, 3])])
            base = _chem_name(self.levels[4][int(self.X[i, 4])])
            solv = _chem_name(self.levels[5][int(self.X[i, 5])])
            return f'code {code} (R1={r1}, R2={r2}, Ligand={lig}, Base={base}, Solvent={solv})'
        if self.name == 'hplc':
            parts = [f'{col}={float(self.X[i, j]):.4g}' for j, (col, _) in enumerate(_HPLC_UNITS)]
            return f'code {code} (' + ', '.join(parts) + ')'
        p = self._clean_params(i)
        parts = [f'{k}={v}' if isinstance(v, str) else f'{k}={v:.4g}' for k, v in p.items()]
        return f'code {code} (' + ', '.join(parts) + ')'

    def describe(self, i):
        """Structured description sent to the external Planner and logged in rounds/*.json."""
        return dict(code=self.codes[i], parameters=self._clean_params(i))

    def changed_fields(self, a, b):
        pa, pb = self._clean_params(a), self._clean_params(b)
        keys = list(dict.fromkeys([*pa.keys(), *pb.keys()]))
        out = []
        for k in keys:
            va, vb = pa.get(k), pb.get(k)
            if va != vb:
                if isinstance(va, float) and isinstance(vb, float) and abs(va - vb) <= 1e-12:
                    continue
                out.append(k)
        return out

    def distances(self, anchor, weights=None):
        """Input-only distance from anchor to all N rows. Never touches objective labels."""
        if self.is_categorical:
            diff = (self.cat_X != self.cat_X[anchor]).astype(float)
            if weights is None:
                return diff.sum(axis=1)
            w = np.asarray(weights, dtype=float)
            return (diff * w[None, :]).sum(axis=1)
        # Masked weighted squared L2 on clean active coordinates (in log-calibrated space).
        dz = self.active_z - self.active_z[anchor]
        m = self.active_mask * self.active_mask[anchor]
        sq = (dz * dz) * m
        if weights is None:
            return sq.sum(axis=1)
        w = np.asarray(weights, dtype=float)
        return (sq * w[None, :]).sum(axis=1)

    def near(self, anchor, blocked, k=10, weights=None):
        dist = self.distances(anchor, weights=weights)
        if blocked:
            dist[list(blocked)] = np.inf
        avail = int(np.isfinite(dist).sum())
        k = min(k, avail)
        if k <= 0:
            return []
        cut = np.partition(dist, k - 1)[k - 1]
        cand = np.flatnonzero(dist <= cut).tolist()
        return sorted(cand, key=lambda i: (dist[i], self.codes[i]))[:k]


class Oracle:
    def __init__(self, name):
        self.name = name
        file = ROOT / (name + ('.npz' if name in HPO else '.csv'))
        self.data_sha256 = hashlib.sha256(file.read_bytes()).hexdigest()
        if self.data_sha256 != json.loads((ROOT / 'manifest.json').read_text())[file.name]:
            raise ValueError('Dataset checksum mismatch: ' + str(file))
        levels = None
        if name in HPO:
            with np.load(file, allow_pickle=False) as z:
                X, raw, self.init, fields = z['X'], z['y'], z['init'], z['fields'].tolist()
            y = (raw - raw.min()) / np.ptp(raw)
            self.raw = raw
            self.source = 'hpob_normalized'
        else:
            with file.open(encoding='utf-8-sig', newline='') as f:
                r = csv.DictReader(f)
                fields = r.fieldnames[:6]
                groups = {}
                for row in r:
                    key = tuple(row[f] if name == 'suzuki' else float(row[f]) for f in fields)
                    groups.setdefault(key, []).append(float(row['objective']))
            keys = sorted(groups)
            if name == 'suzuki':
                levels = [sorted(set(c)) for c in zip(*keys)]
                X = np.array([[v.index(x) for x, v in zip(row, levels)] for row in keys], float)
            else:
                X = np.asarray(keys, float)
            y = np.array([fmean(groups[k]) for k in keys])
            self.source = 'table_mean' if name == 'hplc' else 'table'
            self.cold_ids = np.flatnonzero(y <= np.median(y))
        if not (np.isfinite(X).all() and np.isfinite(y).all() and np.ptp(y) > 0 and len(y) == len(X)):
            raise ValueError('Invalid data')
        self._scores = y
        self.domain = Domain(name, X, fields, levels)
        self.fmt = self.domain.fmt

    def cold(self, seed, count):
        if self.name in HPO:
            ids = self.init[seed % 5]
        else:
            ids = np.random.default_rng(seed).choice(self.cold_ids, size=count, replace=False)
        if len(set(ids)) != count:
            raise ValueError('Invalid cold start')
        return [self.observe(int(x), 0, i) for i, x in enumerate(ids)]

    def same(self, x, y):
        return x == y

    def legal(self, x):
        return type(x) == int and 0 <= x < len(self._scores)

    def load_observation(self, data):
        return Observation(**data)

    def score(self, points):
        if not all(map(self.legal, points)):
            raise ValueError('Invalid table key')
        return [(float(self._scores[i]), self.source) for i in points]

    def observe(self, x, step, length):
        y, source = self.score([x])[0]
        return Observation(length, x, y, source, step)

    def offline(self):
        y = self._scores
        return dict(
            opt=float(y.max()),
            span=float(np.ptp(y)),
            q95=float(np.quantile(y, 0.95)),
            raw_min=float(self.raw.min()) if self.name in HPO else None,
            raw_span=float(np.ptp(self.raw)) if self.name in HPO else None,
        )


def build_task(name):
    from .finite_policy import Policy
    from .trie import FiniteGrammar
    oracle = Oracle(name)
    return SimpleNamespace(
        name=name,
        title=TITLES[name],
        oracle=oracle,
        make_grammar=lambda lm: FiniteGrammar(lm, oracle.domain.codes),
        make_policy=lambda method, imp, arm, seed, path: Policy(oracle.domain, method, imp, arm, path),
    )

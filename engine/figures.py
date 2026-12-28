"""Offline four-metric charts and their per-iteration source tables."""

import csv
import math
from pathlib import Path
from statistics import fmean

import config
from .report import read, table

FIELDS = {"BSF": "BSF", "PoolMean": "pool_this_round", "Mean": "Mean", "Top10": "Top10"}
TITLES = {
    "BSF": "Best so far",
    "PoolMean": "Pool mean",
    "Mean": "Mean selected score",
    "Top10": "Top-10 mean",
}
TASK_META = {
    "hplc": ("HPLC  \u00b7  Replicate mean", "figure1_hplc"),
    "suzuki": ("Suzuki\u2013Miyaura  \u00b7  Yield", "figure1_suzuki"),
    "xgboost": ("HPO-B 6767 / 31  \u00b7  XGBoost", "figure1_xgboost"),
    "svm": ("HPO-B 5891 / 9889  \u00b7  SVM", "figure1_svm"),
    "catechol": ("Reaction optimization  ·  Catechol", "figure1_catechol"),
    "peptide": ("Peptide design  ·  Peptide-AMP", "figure1_peptide"),
    "drd2": ("Molecular design  ·  SMILES-DRD2", "figure1_drd2"),
}
NAMES = {
    "E0": "GGOLLuM",
    "E1": "Memory only",
    "E2": "Hypothesis only",
    "E3": "Full method",
    "E4": "Large planner",
    "E5": "Closed planner",
    "E6": "Random local test",
    "E7": "Raw history",
    "E8": "Fixed allocation",
    "E9": "Guided only",
}
STYLES = [
    ("#4C318F", "-", "o"),
    ("#007D77", (0, (4, 2)), "s"),
    ("#2671AD", (0, (1, 1.5)), "^"),
    ("#C74722", "-", "D"),
    ("#A13276", (0, (5, 1.6, 1, 1.6)), "v"),
    ("#946000", (0, (6, 2)), "P"),
    ("#58616F", (0, (2, 1)), "X"),
    ("#648529", (0, (5, 2, 1, 2)), "<"),
]


def _quantile(xs, q):
    pos = (len(xs) - 1) * q
    left = int(pos)
    return xs[left] + (xs[math.ceil(pos)] - xs[left]) * (pos - left)


def _trajectory(folder, rounds):
    path = folder / "trajectory.csv"
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    return trajectory(
        rows, rounds, read(folder / "initial.json") if (folder / "initial.json").is_file() else None, path
    )


def trajectory(rows, rounds, initial, path):
    if [int(r["step"]) for r in rows] != list(range(1, rounds + 1)):
        raise ValueError(f"Missing, duplicate or unordered iteration in {path}")
    result = {metric: {} for metric in FIELDS}
    if initial:
        result["BSF"][0] = max(float(o["y"]) for o in initial)
    for t, row in enumerate(rows, 1):
        for metric, column in FIELDS.items():
            if metric == "Top10" and t < 10:
                continue
            value = float(row[column])
            if not math.isfinite(value):
                raise ValueError(f"Invalid {column} at iteration {t} in {path}")
            result[metric][t] = value
    return result


def summarize(root, plan, methods):
    seeds = plan["seeds"]
    initial_by_seed, groups = {}, {}
    for name in methods:
        samples = []
        for seed in seeds:
            folder = root / name / f"seed_{seed:03d}"
            initial = read(folder / "initial.json") if (folder / "initial.json").is_file() else None
            if initial_by_seed.setdefault(seed, initial) != initial:
                raise ValueError(f"Cold start mismatch for {name}, seed {seed}")
            samples.append(_trajectory(folder, plan["rounds"]))
        groups[name] = samples
    return aggregate_curves(groups)


def aggregate_curves(groups):
    curves, source = {}, []
    for name, samples in groups.items():
        curves[name] = {}
        for metric in FIELDS:
            steps = list(samples[0][metric])
            points = []
            for t in steps:
                ys = sorted(s[metric][t] for s in samples)
                point = dict(
                    experiment=name,
                    metric=metric,
                    step=t,
                    n=len(ys),
                    mean=fmean(ys),
                    q25=_quantile(ys, 0.25) if len(ys) > 1 else None,
                    q75=_quantile(ys, 0.75) if len(ys) > 1 else None,
                )
                points.append(point)
                source.append(point)
            curves[name][metric] = points
    return curves, source


def _label(name):
    if name in NAMES:
        return f"{name}  {NAMES[name]}"
    prefix, _, n = name.partition("_")
    title = {"PLAN": "Plan interval", "PROBE": "Test interval", "MEM": "Memory size"}.get(prefix)
    return f"{title} {n if n != '0' else 'off'}" if title else name


def _pages(methods):
    main = [m for m in methods if m in NAMES and m not in ("E8", "E9")]
    if len(methods) <= 8:
        return [("", methods)]
    extra = [m for m in methods if m not in main]
    pages = [("", main)] if main else []
    for prefix, tag in [
        ("PLAN_", "planning"),
        ("PROBE_", "verification"),
        ("MEM_", "memory"),
        ("E", "branches"),
    ]:
        selected = [n for n in extra if n.startswith(prefix)]
        if selected:
            pages.append(("_" + tag, (["E3"] if "E3" in main else []) + selected))
            extra = [n for n in extra if n not in selected]
    if extra:
        pages.append(("_additional", extra))
    pages[0] = ("", pages[0][1])
    out = []
    for suffix, names in pages:
        for i in range(0, len(names), 8):
            out.append((suffix + (f"_{1 + i // 8}" if i else ""), names[i : i + 8]))
    return out


def _styles(names):
    indices = {f"E{i}": i for i in range(8)}
    used = {indices[n] for n in names if n in indices}
    free = iter(i for i in (0, 1, 2, 4, 5, 6, 7, 3) if i not in used)
    return {n: STYLES[indices[n] if n in indices else next(free)] for n in names}


def _draw(target, plan, names, curves, wide, formats, dpi=600):
    import matplotlib as mpl
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.ticker import MaxNLocator
    from .audit_panel_alignment import require_matplotlib_panel_alignment

    rc = {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 8,
        "axes.labelsize": 8.5,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.65,
        "axes.edgecolor": "#465260",
        "axes.labelcolor": "#202B39",
        "text.color": "#202B39",
        "xtick.color": "#394859",
        "ytick.color": "#394859",
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "path.simplify": False,
        "text.usetex": False,
    }
    task_title = (
        plan.get("title") or TASK_META.get(plan.get("task", ""), (plan.get("task", "Task"), "figure1"))[0]
    )
    with mpl.rc_context(rc):
        width_mm = 180 if wide else 124
        width = width_mm / 25.4
        cols = min(len(names), 3 if wide and len(names) not in (4, 8) else 2)
        legend_h = 0.23 * math.ceil(len(names) / cols) + 0.09
        height = 4.57 + legend_h
        fig = Figure(figsize=(width, height), dpi=300, facecolor="white")
        FigureCanvasAgg(fig)
        axes = fig.subplots(2, 2 if wide else 1, sharex=True, squeeze=False)
        fig.subplots_adjust(
            left=0.71 / width,
            right=1 - 0.20 / width,
            top=1 - 0.58 / height,
            bottom=(legend_h + 0.46) / height,
            hspace=0.20,
            wspace=0.34,
        )
        n = len(plan["seeds"])
        t = plan["rounds"]
        fig.text(0.5, 1 - 0.15 / height, task_title, size=11, weight="bold", ha="center", va="center")
        note = (
            f"Mean across {n} seeds    /    Shading: 25th–75th percentiles"
            if n > 1
            else f"Single seed ({plan['seeds'][0]})    /    No uncertainty band"
        )
        note = plan.get("note", note)
        fig.text(0.5, 1 - 0.36 / height, note, ha="center", va="center", size=7.2, color="#4E5D70")
        if plan.get("tiny"):
            fig.text(
                0.5,
                0.085 / height,
                "Smoke test only  ·  Randomly initialized model",
                ha="center",
                va="center",
                size=7.1,
                color="#984122",
            )
        styles = _styles(names)
        handles = {}
        for k, (ax, metric) in enumerate(zip(axes.flat, FIELDS)):
            ax.set_ylabel(TITLES[metric], labelpad=5)
            ax.set_xlim(-0.012 * t, 1.012 * t)
            stride_x = max(1, math.ceil(t / 6))
            for ticks in range(6, 2, -1):
                if t % ticks == 0:
                    stride_x = t // ticks
                    break
            tick_positions = list(range(0, t + 1, stride_x))
            if tick_positions[-1] != t:
                if t - tick_positions[-1] < 0.7 * stride_x:
                    tick_positions.pop()
                tick_positions.append(t)
            ax.set_xticks(tick_positions)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3))
            ax.ticklabel_format(axis="y", style="plain", useOffset=False)
            ax.tick_params(length=2.4, width=0.6, pad=3)
            ax.set_axisbelow(True)
            ax.grid(True, color="#DDE3EB", linewidth=0.45)
            ax.margins(y=0.12)
            if k >= axes.size // 2:
                ax.set_xlabel("Iteration", labelpad=3)
            if not curves[names[0]][metric]:
                ax.grid(False)
                ax.text(
                    0.5,
                    0.5,
                    "Available after 10 iterations",
                    transform=ax.transAxes,
                    ha="center",
                    va="center",
                    size=8,
                    color="#677789",
                )
                ax.set_yticks([])
                continue
            for i, name in enumerate(names):
                points = curves[name][metric]
                x = [p["step"] for p in points]
                y = [p["mean"] for p in points]
                color, style, marker = styles[name]
                if n > 1:
                    lo = [p["q25"] for p in points]
                    hi = [p["q75"] for p in points]
                    if len(points) > 1:
                        ax.fill_between(x, lo, hi, color=color, alpha=0.15, linewidth=0, zorder=1)
                    else:
                        ax.vlines(x, lo, hi, color=color, lw=2, alpha=0.5)
                stride = max(2, round(len(x) / 7))
                (line,) = ax.plot(
                    x,
                    y,
                    color=color,
                    lw=1.5 if name == "E3" else 1.18,
                    linestyle=style,
                    marker=marker,
                    markersize=3.2,
                    markeredgewidth=0.75,
                    markerfacecolor="white",
                    markevery=(i % min(stride, len(x)), stride),
                    label=plan.get("labels", {}).get(
                        name, name if plan.get("drd2_fixed") and name in ("E0", "E3") else _label(name)
                    ),
                    zorder=2 + i * 0.05,
                )
                handles.setdefault(name, line)
        fig.align_ylabels(axes)
        fig.legend(
            handles=list(handles.values()),
            loc="lower center",
            bbox_to_anchor=(0.5, (0.19 if plan.get("tiny") else 0.08) / height),
            ncol=cols,
            fontsize=7.6,
            handlelength=2.65,
            handletextpad=0.6,
            columnspacing=1.6,
            borderaxespad=0,
            borderpad=0,
            labelspacing=0.65,
        )
        fig.canvas.draw()
        require_matplotlib_panel_alignment(
            fig,
            json_out=target.with_suffix(".alignment.json"),
            tolerance_pt=1.5,
            gutter_tolerance_pt=1.5,
            strict=True,
        )
        if "pdf" in formats:
            fig.savefig(target.with_suffix(".pdf"), facecolor="white")
        if "svg" in formats:
            fig.savefig(target.with_suffix(".svg"), facecolor="white")
        if "png" in formats:
            fig.savefig(target.with_suffix(".png"), dpi=dpi, facecolor="white")
        fig.clear()


def export(root, automatic=False):
    root = Path(root)
    plan = read(root / "protocol.json")
    candidates = sorted(p.parent.name for p in root.glob("*/arm.json"))
    complete = [
        m
        for m in candidates
        if all((root / m / f"seed_{s:03d}" / "trajectory.csv").is_file() for s in plan["seeds"])
    ]
    wanted = getattr(config, "PLOT_METHODS", None)
    methods = (
        complete if wanted is None else list(dict.fromkeys([wanted] if isinstance(wanted, str) else wanted))
    )
    missing = [m for m in methods if m not in complete]
    if missing or not methods:
        msg = f"No complete paired data for {missing or 'the requested plot'}. Available: {complete}"
        if automatic:
            print(msg)
            return
        raise ValueError(msg)
    formats = tuple(dict.fromkeys(getattr(config, "PLOT_FORMATS", None) or ("png", "pdf", "svg")))
    curves, source = summarize(root, plan, methods)
    return render(root / "figures", plan, methods, curves, source, formats, automatic)


def render(output, plan, methods, curves, source, formats, automatic=False):
    output.mkdir(exist_ok=True)
    table(output / "figure_data.csv", source)
    try:
        import matplotlib  # noqa: F401
    except ImportError as e:
        msg = "Plotting requires matplotlib. Run ACTION='plot' after installing matplotlib."
        if automatic:
            print(msg)
            return
        raise RuntimeError(msg) from e
    stem = TASK_META.get(plan.get("task", ""), ("", "figure1"))[1]
    for suffix, names in _pages(methods):
        _draw(
            output / (stem + suffix),
            plan,
            names,
            curves,
            False,
            formats,
            getattr(config, "PLOT_DPI", None) or 300,
        )
        if getattr(config, "PLOT_FOUR_METRICS", True):
            _draw(
                output / ("four_metrics" + suffix),
                plan,
                names,
                curves,
                True,
                formats,
                getattr(config, "PLOT_DPI", None) or 300,
            )
    print("Paper figures:", output)
    return output

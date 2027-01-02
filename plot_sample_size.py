"""
Tables and plots for the sample-size sweep (sample_size_sweep.py).

  python plot_sample_size.py                       # all datasets under results/sample_size
  python plot_sample_size.py --datasets ZINC MNIST

For each dataset folder results/sample_size/<modality>/<dataset>/ and each depth regime
(ln = depth follows l_n, fixed = 1 layer at every size) it writes
  <dataset>_excess_risk_<ln|fixed>_depth.csv   one row per (setting, n_train): test RMSE + other test metrics
  <dataset>_excess_risk_<ln|fixed>_depth.png   excess risk (test RMSE) vs number of training samples (log2 x-axis)
  <dataset>_excess_risk_<ln|fixed>_depth.pdf
RMSE: regression (ZINC) = RMSE of the predicted values; classification = RMSE between the predicted
class probabilities and the one-hot labels (square root of the multi-class Brier score).
"""
import argparse
import csv
import glob
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import matplotlib.transforms  # noqa: E402
import numpy as np  # noqa: E402

SETTING_ORDER = ["euclidean", "hyperbolic_c0.001", "hyperbolic_c0.1", "hyperbolic_c1", "hyperbolic_c10"]
# Okabe-Ito colour-blind-safe categorical colours, one clearly different hue per setting.
# Every line also has its own marker and line style, so identity never relies on colour alone.
STYLE = {"euclidean": dict(color="#000000", ls="--", marker="s"),
         "hyperbolic_c0.001": dict(color="#CC79A7", ls="-", marker="v"),
         "hyperbolic_c0.1": dict(color="#0072B2", ls="-", marker="o"),
         "hyperbolic_c1": dict(color="#009E73", ls="-", marker="^"),
         "hyperbolic_c10": dict(color="#D55E00", ls="-", marker="D")}
TEXT, TEXT2 = "#191919", "#666666"


def collect(run_root, depths=None):
    """One row per finished run JSON (training runs only, not *_eval.json).
    depths: {n_train: n_layers}; keep only runs on this size grid with this depth (other runs stay on disk)."""
    rows = []
    for path in glob.glob(os.path.join(run_root, "*", "*", "*.json")):
        if path.endswith("_eval.json"):
            continue
        with open(path) as f:
            r = json.load(f)
        best, args = r["best"], r["args"]
        if not best or best.get("test_all") is None:
            continue
        t = best["test_all"]
        n = r.get("n_train", args.get("n_train_effective"))
        if depths is not None and depths.get(n) != args["n_layers"]:
            continue
        rows.append({"dataset": args["dataset"], "setting": r.get("setting", args["mode"]),
                     "n_train": n, "n_layers": args["n_layers"],
                     "seed": args["seed"], "best_epoch": best["epoch"], "epochs_run": len(r["history"]),
                     "test_rmse": t.get("rmse"), "test_loss": t.get("loss"), "test_acc": t.get("acc"),
                     "test_mae": t.get("mae"), "test_macro_f1": t.get("macro_f1"),
                     "val_" + ("mae" if "mae" in t else "acc"): best["val"],
                     "time_s": r.get("total_time_s"), "json": os.path.relpath(path, run_root)})
    order = {s: i for i, s in enumerate(SETTING_ORDER)}
    rows.sort(key=lambda x: (order.get(x["setting"], 99), x["setting"], x["n_train"], x["seed"]))
    return rows


def write_table(rows, path):
    if not rows:
        return
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def pow2_label(n):
    k = math.log2(n)
    return r"$2^{%d}$" % round(k) if abs(k - round(k)) < 1e-9 else r"$2^{%.2f}$" % k


def setting_label(setting, regime, n_layers):
    """Legend entry: TR = Euclidean transformer, MR = hyperbolic one (with its curvature c)."""
    depth = r"growing depth $l_n$" if regime == "ln" else r"fixed depth $L={}$".format(n_layers)
    if setting == "euclidean":
        return "TR, " + depth
    return r"MR, {}, $c={}$".format(depth, setting.replace("hyperbolic_c", ""))


def place_legend(fig, ax, curves, **kw):
    """Legend inside the axes without covering a curve: try every corner, extending the y-range
    step by step, and keep the first corner that is free."""
    lo, hi = ax.get_ylim()
    logx = [(np.log2(xs), ys) for xs, ys in curves]
    dense = [(2 ** np.linspace(x[0], x[-1], 400), x, y) for x, y in logx]
    pts = np.concatenate([np.column_stack([g, np.interp(np.log2(g), x, y)]) for g, x, y in dense])
    for grow in np.arange(0, 1.55, 0.05):
        for loc in ("upper right", "lower left", "upper left", "lower right"):
            d = grow * (hi - lo)
            ax.set_ylim((lo, hi + d) if loc.startswith("upper") else (lo - d, hi))
            leg = ax.legend(loc=loc, **kw)
            fig.canvas.draw()
            box = leg.get_window_extent().padded(6 * fig.dpi / 72)     # room for the markers
            q = ax.transData.transform(pts)
            if not ((q[:, 0] > box.x0) & (q[:, 0] < box.x1) & (q[:, 1] > box.y0) & (q[:, 1] < box.y1)).any():
                return leg
    return leg


def plot_dataset(rows, base, regime):
    """Excess risk vs n, one line per setting; writes base.png and base.pdf. regime: ln | fixed (depth)."""
    rows = [r for r in rows if r["test_rmse"] is not None]
    if not rows:
        return None
    fig, ax = plt.subplots(figsize=(7.0, 5.0), dpi=150)
    settings = [s for s in SETTING_ORDER if any(r["setting"] == s for r in rows)]
    settings += sorted({r["setting"] for r in rows} - set(settings))
    curves = []
    for s in settings:
        pts = sorted((r["n_train"], r["test_rmse"]) for r in rows if r["setting"] == s)
        xs, ys = zip(*pts)
        curves.append((xs, ys))
        n_layers = next(r["n_layers"] for r in rows if r["setting"] == s)
        st = STYLE.get(s, dict(color=TEXT2, ls=":", marker="x"))
        ax.plot(xs, ys, lw=2, ms=7, label=setting_label(s, regime, n_layers), markeredgecolor="white", markeredgewidth=1, **st)
    ax.set_xscale("log", base=2)
    # one tick per training size that was run, written as a power of 2 (2^k, or 2^k.kk if n is not one)
    ns = sorted({r["n_train"] for r in rows})
    ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator(ns))
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xticklabels([pow2_label(n) for n in ns], fontsize=12)
    ax.set_xlabel("Number of training samples n (log scale)", color=TEXT, fontsize=14)
    ax.set_ylabel("Excess Risk", color=TEXT, fontsize=14)
    ax.grid(True, which="major", color="#e6e6e6", lw=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bbbbbb")
    ax.tick_params(colors=TEXT2, labelsize=12)
    fig.tight_layout()
    leg = place_legend(fig, ax, curves, frameon=True, framealpha=0.9, edgecolor="#dddddd",
                       fontsize=11, handlelength=2.8, labelspacing=0.45)
    for t in leg.get_texts():
        t.set_color(TEXT)
    # sizes almost equal on the log axis (e.g. 1,000 and 1,024): push their labels apart
    labels, frac = ax.get_xticklabels(), [ax.transAxes.inverted().transform(ax.transData.transform((n, 0)))[0] for n in ns]
    for i in range(1, len(ns)):
        if frac[i] - frac[i - 1] < 0.06:
            for lab, dx in ((labels[i - 1], -11), (labels[i], 11)):
                lab.set_transform(lab.get_transform() + matplotlib.transforms.ScaledTranslation(dx / 72, 0, fig.dpi_scale_trans))
    fig.savefig(base + ".png", bbox_inches="tight")
    fig.savefig(base + ".pdf", bbox_inches="tight")
    plt.close(fig)
    return base + ".png"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "sample_size"))
    p.add_argument("--datasets", nargs="+", default=None)
    a = p.parse_args()
    # lazy import: sample_size_sweep imports this module
    from sample_size_sweep import N_TRAIN, START, depth_of, output_base, sizes_for
    for ds_dir in sorted(glob.glob(os.path.join(a.root, "*", "*"))):
        ds = os.path.basename(ds_dir)
        if ds not in N_TRAIN or (a.datasets and ds not in a.datasets):
            continue
        for regime in ("ln", "fixed"):
            depths = {n: depth_of(regime, ds, n) for n in sizes_for(N_TRAIN[ds], START[ds])}
            rows = collect(os.path.join(ds_dir, "runs"), depths)
            base = output_base(ds_dir, ds, regime)
            write_table(rows, base + ".csv")
            out = plot_dataset(rows, base, regime)
            print("{} [{} depth]: {} runs -> {}".format(ds, regime, len(rows), out))


if __name__ == "__main__":
    main()

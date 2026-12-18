"""
Tables and plots for the sample-size sweep (sample_size_sweep.py).

  python plot_sample_size.py                       # all datasets under results/sample_size
  python plot_sample_size.py --root results/sample_size --datasets ZINC

For each dataset folder results/sample_size/<modality>/<dataset>/ it writes
  <dataset>_test_rmse_vs_ntrain.csv   one row per (setting, n_train): test RMSE + other test metrics
  <dataset>_test_rmse_vs_ntrain.png   test RMSE vs number of training samples (log2 x-axis)
  <dataset>_test_rmse_vs_ntrain.pdf
RMSE: regression (ZINC) = RMSE of the predicted values; classification = RMSE between the predicted
class probabilities and the one-hot labels (square root of the multi-class Brier score).
"""
import argparse
import csv
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SETTING_ORDER = ["euclidean", "hyperbolic_c0.1", "hyperbolic_c1", "hyperbolic_c10"]
LABELS = {"euclidean": "Euclidean", "hyperbolic_c0.1": "Hyperbolic c = 0.1",
          "hyperbolic_c1": "Hyperbolic c = 1", "hyperbolic_c10": "Hyperbolic c = 10"}
# curvature is an ordered magnitude -> one blue hue, light -> dark; Euclidean = neutral dashed reference.
# Every line also has its own marker and an end label, so identity never relies on colour alone.
STYLE = {"euclidean": dict(color="#666666", ls="--", marker="s"),
         "hyperbolic_c0.1": dict(color="#6aabf1", ls="-", marker="o"),
         "hyperbolic_c1": dict(color="#257de0", ls="-", marker="^"),
         "hyperbolic_c10": dict(color="#0f4a96", ls="-", marker="D")}
TEXT, TEXT2 = "#191919", "#666666"


def collect(run_root):
    """One row per finished run JSON (training runs only, not *_eval.json)."""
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
        rows.append({"dataset": args["dataset"], "setting": r.get("setting", args["mode"]),
                     "n_train": r.get("n_train", args.get("n_train_effective")), "n_layers": args["n_layers"],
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


def plot_dataset(rows, dataset, out_dir):
    rows = [r for r in rows if r["test_rmse"] is not None]
    if not rows:
        return None
    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=150)
    settings = [s for s in SETTING_ORDER if any(r["setting"] == s for r in rows)]
    settings += sorted({r["setting"] for r in rows} - set(settings))
    ends = []
    for s in settings:
        pts = sorted((r["n_train"], r["test_rmse"]) for r in rows if r["setting"] == s)
        xs, ys = zip(*pts)
        st = STYLE.get(s, dict(color=TEXT2, ls=":", marker="x"))
        ax.plot(xs, ys, lw=2, ms=6, label=LABELS.get(s, s), markeredgecolor="white", markeredgewidth=1, **st)
        ends.append([xs[-1], ys[-1], LABELS.get(s, s)])
    ax.set_xscale("log", base=2)
    ax.set_xlabel("Number of training samples n (log scale)", color=TEXT)
    ax.set_ylabel("Test RMSE", color=TEXT)
    ax.set_title("{}: test RMSE vs. training set size".format(dataset), color=TEXT, loc="left", fontsize=11)
    ax.grid(True, which="major", color="#e6e6e6", lw=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bbbbbb")
    ax.tick_params(colors=TEXT2)
    # direct end labels, nudged apart vertically so they do not overlap
    lo, hi = ax.get_ylim()
    gap = 0.045 * (hi - lo)
    ends.sort(key=lambda e: e[1])
    for i in range(1, len(ends)):
        ends[i][1] = max(ends[i][1], ends[i - 1][1] + gap)
    for x, y, lab in ends:
        ax.annotate(lab, (x, y), xytext=(8, 0), textcoords="offset points", va="center", fontsize=8, color=TEXT)
    # every line is named at its end (labels kept apart above), so no separate legend is needed
    fig.tight_layout()
    base = os.path.join(out_dir, "{}_test_rmse_vs_ntrain".format(dataset))
    fig.savefig(base + ".png", bbox_inches="tight")
    fig.savefig(base + ".pdf", bbox_inches="tight")
    plt.close(fig)
    return base + ".png"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "sample_size"))
    p.add_argument("--datasets", nargs="+", default=None)
    a = p.parse_args()
    for ds_dir in sorted(glob.glob(os.path.join(a.root, "*", "*"))):
        ds = os.path.basename(ds_dir)
        if a.datasets and ds not in a.datasets:
            continue
        rows = collect(os.path.join(ds_dir, "runs"))
        write_table(rows, os.path.join(ds_dir, "{}_test_rmse_vs_ntrain.csv".format(ds)))
        out = plot_dataset(rows, ds, ds_dir)
        print("{}: {} runs -> {}".format(ds, len(rows), out))


if __name__ == "__main__":
    main()

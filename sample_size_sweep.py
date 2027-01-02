"""
Sample-size sweep: excess risk (test RMSE) as a function of the number of training samples.

For every dataset with n training samples the model is trained on
  start, 2*start, ...    (every power of 2 from the start of the dataset up to, but excluding, n),
  n                      (the full training set),
as nested random subsets (same split_seed). The start (START) is 128 for graphs and
1024 for vision and language. Each size is trained in every setting:
Euclidean and hyperbolic with curvature c in {0.001, 0.1, 1, 10}. Two depth regimes:
  --depth ln     the number of layers follows l_n = 1 + floor(log2(n/n0)/2) for each size,
                 n0 = 32 for MNIST and dbpedia_l3, 128 for the other datasets (LN_BASE)
  --depth fixed  every size uses the same depth, FIXED_DEPTH = 1 layer, for all datasets
A fixed-depth run whose depth equals l_n is the same run as the l_n one (same run name). The fixed
sweep skips those and takes them from the l_n sweep, so both sweeps can run in parallel.

Datasets run sequentially; every run is a separate process started with --resume, so rerunning
the sweep (e.g. after a Slurm time-out) skips finished runs and continues others. After every
training size the table and plot of the dataset (for this depth regime) are regenerated.

Outputs (per dataset):
  results/sample_size/<modality>/<dataset>/runs/...                         per-run JSON + best.pt
  results/sample_size/<modality>/<dataset>/<dataset>_excess_risk_<ln|fixed>_depth.csv / .png / .pdf
  results/sample_size/<modality>/<dataset>/logs/<run>.log

  python sample_size_sweep.py --modality graph --depth ln
  python sample_size_sweep.py --modality graph --depth fixed --datasets ZINC
  python sample_size_sweep.py --modality vision --depth fixed --list     # show the planned runs only
"""
import argparse
import math
import os
import subprocess
import sys
import time

from hyptrans.layers import num_transformer_layers
from plot_sample_size import collect, plot_dataset, write_table

ROOT = os.path.dirname(os.path.abspath(__file__))

MODALITIES = {
    "graph": ("graph_transformer.py", ["ZINC", "PATTERN", "CLUSTER"]),
    "vision": ("vision_transformer.py", ["MNIST", "CIFAR10"]),
    "language": ("language_transformer.py", ["wordnet_hypernym", "dbpedia_l3"]),
}
# number of training samples of the full training split (as used by the training scripts)
N_TRAIN = {"ZINC": 10000, "PATTERN": 10000, "CLUSTER": 10000, "MNIST": 55000, "CIFAR10": 45000,
           "wordnet_hypernym": 160000, "dbpedia_l3": 240942}
# smallest training size
START = {"ZINC": 128, "PATTERN": 128, "CLUSTER": 128, "MNIST": 1024, "CIFAR10": 1024,
         "wordnet_hypernym": 1024, "dbpedia_l3": 1024}
# n0 in l_n = 1 + floor(log2(n/n0)/2), growing-depth regime
LN_BASE = {"ZINC": 128, "PATTERN": 128, "CLUSTER": 128, "MNIST": 32, "CIFAR10": 128,
           "wordnet_hypernym": 128, "dbpedia_l3": 32}
FIXED_DEPTH = 1     # number of layers of the fixed-depth regime, all datasets
SETTINGS = {
    "euclidean": ["--mode", "euclidean"],
    "hyperbolic_c0.001": ["--mode", "hyperbolic", "--c", "0.001"],
    "hyperbolic_c0.1": ["--mode", "hyperbolic", "--c", "0.1"],
    "hyperbolic_c1": ["--mode", "hyperbolic", "--c", "1.0"],
    "hyperbolic_c10": ["--mode", "hyperbolic", "--c", "10.0"],
}


def sizes_for(n, start):
    """Powers of 2 from start up to (excluding) n, then n itself."""
    pows = [2 ** i for i in range(int(math.log2(start)), int(math.log2(n)) + 1) if start <= 2 ** i < n]
    return pows + [n]


def depth_of(regime, ds, n):
    return num_transformer_layers(n, LN_BASE[ds]) if regime == "ln" else FIXED_DEPTH


def output_base(ds_dir, ds, regime):
    return os.path.join(ds_dir, "{}_excess_risk_{}_depth".format(ds, regime))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--modality", choices=list(MODALITIES), required=True)
    p.add_argument("--datasets", nargs="+", default=None)
    p.add_argument("--settings", nargs="+", default=list(SETTINGS), choices=list(SETTINGS))
    p.add_argument("--depth", choices=["ln", "fixed"], required=True, help="depth regime (see above)")
    p.add_argument("--start", type=int, default=None, help="smallest training size (default: START of the dataset)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--min_steps", type=int, default=2000, help="minimum optimizer steps per run (small n)")
    p.add_argument("--max_val", type=int, default=5000, help="validation subset size for model selection")
    p.add_argument("--out_root", default=os.path.join(ROOT, "results", "sample_size"))
    p.add_argument("--extra", default="", help="extra arguments for every run, e.g. '--epochs 2 --max_batches 3'")
    p.add_argument("--list", action="store_true")
    a = p.parse_args()

    script, default_ds = MODALITIES[a.modality]
    datasets = a.datasets or default_ds
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    n_fail = 0
    for ds in datasets:
        sizes = sizes_for(N_TRAIN[ds], a.start or START[ds])
        depths = {n: depth_of(a.depth, ds, n) for n in sizes}
        ds_dir = os.path.join(a.out_root, a.modality, ds)
        run_root, log_dir = os.path.join(ds_dir, "runs"), os.path.join(ds_dir, "logs")
        shared = [n for n in sizes if a.depth == "fixed" and depths[n] == depth_of("ln", ds, n)]
        print("=== {} | n={} | depth {} | (size, layers) {} | settings {}".format(
            ds, N_TRAIN[ds], a.depth, [(n, depths[n]) for n in sizes], a.settings), flush=True)
        if shared:
            print("    sizes {}: fixed depth = l_n, these runs come from the l_n sweep".format(shared), flush=True)
        if a.list:
            print("    {} runs".format((len(sizes) - len(shared)) * len(a.settings)))
            continue
        os.makedirs(log_dir, exist_ok=True)
        for n in sizes:                       # all settings of one size before the next size
            if n in shared:
                continue
            for st in a.settings:
                log = os.path.join(log_dir, "{}_{}_L{}_n{}_seed{}.log".format(ds, st, depths[n], n, a.seed))
                cmd = [sys.executable, os.path.join(ROOT, script), "--dataset", ds, *SETTINGS[st],
                       "--n_train", str(n), "--n_layers", str(depths[n]), "--seed", str(a.seed), "--out_dir", run_root, "--resume",
                       "--min_steps", str(a.min_steps), "--max_val", str(a.max_val), *a.extra.split()]
                t0 = time.time()
                with open(log, "a") as f:
                    f.write("=== {} {}\n".format(time.strftime("%F %T"), " ".join(cmd)))
                    f.flush()
                    status = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=ROOT, env=env)
                final = [l for l in open(log) if l.startswith("FINAL")]
                if status == 0 and final:
                    print("{} {}".format(time.strftime("%F %T"), final[-1].split(" | -> ")[0].strip()), flush=True)
                else:
                    n_fail += 1
                    print("{} !!! FAILED {} {} n={} (exit {}, {:.0f}s), see {}".format(
                        time.strftime("%F %T"), ds, st, n, status, time.time() - t0, log), flush=True)
            rows = collect(run_root, depths)
            base = output_base(ds_dir, ds, a.depth)
            write_table(rows, base + ".csv")
            plot_dataset(rows, base, a.depth)
    print("sweep done, {} failed run(s)".format(n_fail))
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()

"""
Sample-size sweep: test RMSE as a function of the number of training samples.

For every dataset with n training samples, k = floor(log2 n) and the model is trained on
2^1, 2^2, ..., 2^k samples (nested random subsets, same split_seed). Each size is trained in
every setting: Euclidean and hyperbolic with curvature c in {0.1, 1, 10}. The number of layers
follows l_n = 1 + floor(log2(n/128)/2) for each size.

Datasets of one modality run sequentially; every run is a separate process started with --resume,
so rerunning the sweep (e.g. after a Slurm time-out) skips finished runs and continues others.
After every training size the results table and the plot of the dataset are regenerated.

Outputs (per dataset):
  results/sample_size/<modality>/<dataset>/runs/...                 per-run JSON + best.pt
  results/sample_size/<modality>/<dataset>/<dataset>_test_rmse_vs_ntrain.csv
  results/sample_size/<modality>/<dataset>/<dataset>_test_rmse_vs_ntrain.png / .pdf
  results/sample_size/<modality>/<dataset>/logs/<run>.log

  python sample_size_sweep.py --modality graph
  python sample_size_sweep.py --modality language --datasets wordnet_hypernym --settings euclidean hyperbolic_c1
  python sample_size_sweep.py --modality vision --list          # show the planned runs only
"""
import argparse
import math
import os
import subprocess
import sys
import time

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
SETTINGS = {
    "euclidean": ["--mode", "euclidean"],
    "hyperbolic_c0.1": ["--mode", "hyperbolic", "--c", "0.1"],
    "hyperbolic_c1": ["--mode", "hyperbolic", "--c", "1.0"],
    "hyperbolic_c10": ["--mode", "hyperbolic", "--c", "10.0"],
}


def sizes_for(n, k_min=1, k_max=None):
    k = int(math.floor(math.log2(n)))
    if k_max is not None:
        k = min(k, k_max)
    return [2 ** i for i in range(k_min, k + 1)]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--modality", choices=list(MODALITIES), required=True)
    p.add_argument("--datasets", nargs="+", default=None)
    p.add_argument("--settings", nargs="+", default=list(SETTINGS), choices=list(SETTINGS))
    p.add_argument("--k_min", type=int, default=1, help="smallest size is 2^k_min")
    p.add_argument("--k_max", type=int, default=None, help="debug: largest size 2^k_max (default floor(log2 n))")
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
        sizes = sizes_for(N_TRAIN[ds], a.k_min, a.k_max)
        ds_dir = os.path.join(a.out_root, a.modality, ds)
        run_root, log_dir = os.path.join(ds_dir, "runs"), os.path.join(ds_dir, "logs")
        print("=== {} | n={} | k={} | sizes {} .. {} | settings {}".format(
            ds, N_TRAIN[ds], int(math.floor(math.log2(N_TRAIN[ds]))), sizes[0], sizes[-1], a.settings), flush=True)
        if a.list:
            print("    {} runs".format(len(sizes) * len(a.settings)))
            continue
        os.makedirs(log_dir, exist_ok=True)
        for n in sizes:                       # all settings of one size before the next size
            for st in a.settings:
                log = os.path.join(log_dir, "{}_{}_n{}_seed{}.log".format(ds, st, n, a.seed))
                cmd = [sys.executable, os.path.join(ROOT, script), "--dataset", ds, *SETTINGS[st],
                       "--n_train", str(n), "--seed", str(a.seed), "--out_dir", run_root, "--resume",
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
            rows = collect(run_root)
            write_table(rows, os.path.join(ds_dir, "{}_test_rmse_vs_ntrain.csv".format(ds)))
            plot_dataset(rows, ds, ds_dir)
    print("sweep done, {} failed run(s)".format(n_fail))
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()

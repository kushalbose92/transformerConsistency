# Transformer consistency: Euclidean vs hyperbolic vanilla Transformers

One vanilla Transformer encoder, run in two modes, for three modalities:

| file | modality | datasets | task / loss / metric |
|---|---|---|---|
| `language_transformer.py` | language (BERT-style encoder) | `wordnet_mammal_hypernym`, `wordnet_hypernym`, `wordnet_lexname`, `dbpedia_l1/l2/l3` | classification, CE, accuracy (+ macro-F1) |
| `vision_transformer.py` | vision (ViT) | `MNIST`, `CIFAR10` | classification, CE, accuracy |
| `graph_transformer.py` | graphs (Graph Transformer) | `ZINC`, `PATTERN`, `CLUSTER` | ZINC: regression, L1, MAE. SBMs: node classification, weighted CE, weighted accuracy |

`--mode euclidean` gives the standard Transformer. `--mode hyperbolic` gives the same
architecture with every internal operation replaced by its Poincaré-ball counterpart.
Inputs enter the ball with `exp0`. Outputs leave it with `log0` **before** the
Euclidean head, so **the loss is always computed in Euclidean space**.

## Code layout

```
hyptrans/manifolds.py    Euclidean and PoincareBall share one interface (all hyperbolic math)
hyptrans/layers.py       Transformer layers written once against that interface; l_n formula
hyptrans/train_utils.py  shared args, defaults, training loop, results JSON
hyptrans/paths.py        data locations (/scratch/work/bosek1/datasets)
language_transformer.py  vision_transformer.py  graph_transformer.py
prepare_language_data.py prepare_vision_data.py prepare_data.sh
run_language.sh run_vision.sh run_graph.sh   (sweeps, via scripts/sweep.sh)
job_array.sh             Slurm array wrapper (one array task = one run)
sample_size_sweep.py sample_size_job.sh plot_sample_size.py   (test RMSE vs. n sweep, see below)
results/                 per-run JSONs, logs, CSV tables and plots (checkpoints are git-ignored)
logs/                    training and Slurm logs
```

## Installation

```bash
python -m venv venv && source venv/bin/activate           # Python 3.11
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu121
```

`dgl` is only needed to read the graph pickles. `nltk`, `pandas` and `huggingface_hub` are only
needed by `prepare_language_data.py`. Datasets are not part of the repository (see `.gitignore`):
point `TC_DATASETS` at your data folder and build it with `prepare_data.sh` (see Datasets below).

Both modes run through the same layer code. Only the manifold object changes, so the
architecture and parameter count are identical. Hyperbolic mode adds one attention
temperature per head when `--attn_score dist` is used, which is +16 parameters at 4 layers.

## Euclidean ↔ hyperbolic correspondence

| operation | Euclidean | hyperbolic (Poincaré ball, curvature −c) |
|---|---|---|
| input features → hidden | `x` | `exp0(x)` |
| residual / embedding sums | `x + y` | Möbius addition `x ⊕_c y` |
| linear layer (Q, K, V, O, FFN) | `Wx + b` | Möbius mat-vec `W ⊗_c x ⊕_c exp0(b)` (per head: each head lives in its own ball) |
| attention score | `q·k/√d_h` | `−τ_h · d_c(q, k)` (geodesic distance, learnable temperature) |
| value aggregation | `Σ_j α_ij v_j` | weighted gyromidpoint (Einstein midpoint) |
| head concatenation | concat | β-concatenation (HNN++) |
| activation | `ReLU(x)` | `exp0(ReLU(log0 x))` |
| LayerNorm, dropout | as usual | in the tangent space at the origin |
| mean pooling (graphs) | masked mean | gyromidpoint |
| head + loss | LayerNorm + head, Euclidean loss | `log0`, then the same LayerNorm + head and loss |

* Both modes can use either attention score through `--attn_score {dot,dist}`. The defaults are
  `dot` for Euclidean and `dist` for hyperbolic. For hyperbolic `dot`, the dot product is taken
  between `log0` vectors.
* `--c` sets the curvature (default 1). `--learn_c` learns it.
* **Scale calibration (tested).** Hyperbolic hidden states have tangent norm ≈ `ln_radius` (1), while
  Euclidean ones have norm ≈ √d (8), because norm 8 would saturate at the boundary of the ball. Left
  uncorrected, this tiny scale made hyperbolic models learn very slowly: MNIST was 22% vs 54% after 2
  short epochs. Ablations ruled out curvature (c = 0.1 and c = 1e-4 were still slow), and near-flat
  space with radius 8 recovered 49%. Two fixes, both applied in both modes:
  * the distance-attention temperature starts at √d_h (`--dist_scale_init`), mirroring the 1/√d_h of
    dot-product attention;
  * a LayerNorm sits in front of the Euclidean head (`--no_head_norm` removes it).

  With both fixes, hyperbolic reached 40% on the same MNIST test, and ZINC val MAE after 2 epochs
  improved from 1.04 to 0.80 (Euclidean: 0.72). The Euclidean model is unaffected.
* All parameters are Euclidean (weights, biases, and embeddings in the tangent space at 0), so plain
  AdamW is used and no Riemannian optimizer is needed.
* The layout is post-LN, as in the original Transformer. `--norm_first` switches to pre-LN.
* Hyperbolic LayerNorm sets its gain at init to `ln_radius/√d`. A gain of 1 would give tangent
  vectors of norm √d = 8, and `exp0` would push every point onto the boundary of the ball.
  Input stems and embeddings are initialised to norm ≈ 1 in **both** modes for the same reason.
* All hyperbolic math was checked numerically against reference formulas, in float64.

## Hyperparameters (all modalities)

* heads = 4, dimension of Q/K/V = 64 (`--d_qkv`, split into 4 heads of 16), feed-forward dim = 64
  (`--d_ff`), and model width `d_model` = 64 (= d_qkv).
* Number of layers: **l_n = 1 + ⌊log₂(n/128)/2⌋**, where n is the number of training samples after
  any `--n_train` subsampling. `--n_layers` overrides it. Resulting depths with the full data:

| dataset | n (train) | l_n |
|---|---|---|
| ZINC / PATTERN / CLUSTER | 10,000 graphs | 4 |
| MNIST | 55,000 (5k held out for val) | 5 |
| CIFAR10 | 45,000 (5k held out for val) | 5 |
| wordnet_mammal_hypernym | 10,467 pairs | 4 |
| wordnet_lexname | 65,692 | 5 |
| wordnet_hypernym | 160,000 pairs | 6 |
| dbpedia_l1/l2/l3 | 240,942 | 6 |

For graph node classification, n counts training **graphs**, not nodes.

The remaining defaults are set per dataset in each file's `DATASET_DEFAULTS`, and any of them can be
overridden on the command line:
* **graphs:** Graph Transformer protocol. Adam with lr 7e-4 (ZINC) or 5e-4 (SBMs), ReduceLROnPlateau
  (factor 0.5), stop when lr < 1e-6, Laplacian PE dims 8/2/2 with random sign flip, dropout 0,
  attention restricted to the adjacency (`--full_graph` attends over all pairs), and bond/edge type
  as a per-head attention bias.
* **vision:** patch 4, AdamW with lr 1e-3 and wd 0.05, cosine schedule with warmup, CIFAR crop/flip
  augmentation.
* **language:** word-level vocabulary built from the training split, AdamW with lr 5e-4, cosine
  schedule with warmup.
* Model selection uses the best validation metric. The test score at that epoch is reported.

## Datasets

All data lives in the shared folder **`/scratch/work/bosek1/datasets/`**, set in
`hyptrans/paths.py` and overridable with `TC_DATASETS`. Nothing is downloaded or cached inside
this project folder.

```
/scratch/work/bosek1/datasets/
  molecules/ZINC.pkl, SBMs/SBM_{PATTERN,CLUSTER}.pkl   graph pickles (already there, from design_choices_GT)
  cache/transformer_consistency_graph/                 processed graph tensors (built on first graph run)
  vision/                                              MNIST, CIFAR10 (torchvision)
  language/<name>/{train,val,test}.jsonl, meta.json    built by prepare_language_data.py
  nltk_data/                                           WordNet 3.0 corpus
  raw/                                                 raw DBpedia CSVs (HF hub cache)
```

* **Graph:** reuses the DGL pickles of `../design_choices_GT` with the same splits. The first run
  converts them into the processed cache above. PATTERN and CLUSTER take a few minutes to convert
  because their pickles are large. Later runs load in seconds.
* **Vision:** torchvision MNIST and CIFAR10.
* **Language** (`prepare_language_data.py`):
  * `wordnet_hypernym`: lexical entailment over the transitive closure of the WordNet 3.0 noun
    hierarchy (743k hypernym + instance-hypernym pairs, the Poincaré-embedding "noun closure").
    Input is `[CLS] hyponym-gloss [SEP] candidate-gloss [SEP]` and the label is "is ancestor".
    100k positives are kept (`--max_pos 0` keeps all), with balanced negatives: half reversed
    pairs, half random non-ancestors.
  * `wordnet_mammal_hypernym`: the same task on the `mammal.n.01` subtree (all pairs).
  * `wordnet_lexname`: noun gloss → one of 26 WordNet supersenses.
  * `dbpedia_l1/l2/l3` *(recommended addition)*: DBpedia hierarchical text classification
    (Wikipedia abstracts with 9 → 70 → 219 classes over 3 ontology levels). It is a standard
    benchmark for hierarchical text classification and is freely downloadable. Training the same
    texts at the three levels shows how label depth interacts with geometry.
  * Other hierarchical options not included here: WOS-46985 (Web of Science, 7/134 classes; its
    download is unreliable) and RCV1-v2/NYT (licensed).

## Usage

```bash
source /scratch/work/bosek1/gnn/bin/activate     # torch 2.4, dgl 2.4 (+ nltk, added for data prep)
bash prepare_data.sh                             # once, login node (internet); writes only to ../datasets

# single runs
python graph_transformer.py    --dataset ZINC     --mode hyperbolic
python vision_transformer.py   --dataset CIFAR10  --mode euclidean
python language_transformer.py --dataset wordnet_hypernym --mode hyperbolic --n_train 20000

# sweeps (datasets x modes x seeds [x n]), sequential
bash run_graph.sh
DATASETS=ZINC SEEDS="0 1" bash run_graph.sh
N_TRAINS="1000 4000 16000 full" bash run_vision.sh  # sample-size sweep, so depth follows l_n

# Slurm: one array task per run (submit from this directory)
LIST=1 bash run_graph.sh                           # -> total: 24 runs (--array=0-23)
sbatch --array=0-23 job_array.sh run_graph.sh
```

Sweep sizes with the default 4 seeds: graph 24 runs, vision 16, language 48 (6 datasets incl. DBpedia l1/l2/l3).

Results go to `results/<modality>/<dataset>/<dataset>_<mode>_L<l>_n<n>_seed<s>.json`, which holds the
arguments, parameter count, best val/test, and per-epoch history. Logs go to `logs/<modality>/` (appended).
`--max_batches`, `--epochs` and `--n_train` are useful for quick tests.

### Checkpoints, resuming, inference

Each run writes `results/<modality>/<dataset>/<run_name>/`:

* `best.pt`: weights at the best validation epoch, plus all arguments.
* `last.pt`: full training state (model, optimizer, scheduler, RNG, history) after every epoch.
  Once training finishes it is shrunk to a small "finished" marker.

```bash
# resume: continue from last.pt; a finished run is not retrained (the sweeps always pass --resume)
python graph_transformer.py --dataset ZINC --mode hyperbolic --resume
# inference: rebuilds the exact architecture/data settings stored in best.pt and evaluates val + test
python graph_transformer.py --dataset ZINC --mode hyperbolic \
    --ckpt results/graph/ZINC/ZINC_hyperbolic_L4_n10000_seed0/best.pt   # -> ..._eval.json
```

`--max_hours` (default 22) stops training before the 24 h Slurm limit, and the results JSON is still
written. Resubmitting the same array task resumes from `last.pt`. A resumed run reproduces an
uninterrupted run exactly. `--no_save_model` disables checkpoints.

## Sample-size sweep (test RMSE vs. n)

`sample_size_sweep.py` trains every dataset on nested subsets (seed 0) whose sizes double from a start size
(128 for graphs, 1024 for vision and language), and finally on the full training set. It runs five settings:
Euclidean (TR), and hyperbolic (MR) with c = 0.001, 0.1, 1 and 10. There are two depth regimes, selected with `--depth`:

* `ln`: depth follows l_n at each size.
* `fixed`: **1 layer** at every size, for all datasets. Where l_n is also 1 (graphs, n = 128 and 256), the run is
  the same as the l_n run (same run name), so the fixed sweep skips it and reuses that run.

Each run uses at least 2,000 optimizer steps (`--min_steps`). Model selection uses at most 5,000
validation samples (`--max_val`). The test set is always the full test split.

| dataset | training sizes | l_n depths | fixed depth |
|---|---|---|---|
| ZINC, PATTERN, CLUSTER | 128 … 8192, 10000 | 1, 1, 2, 2, 3, 3, 4, 4 | 1 |
| MNIST | 1024 … 32768, 55000 | 2, 3, 3, 4, 4, 5, 5 | 1 |
| CIFAR10 | 1024 … 32768, 45000 | 2, 3, 3, 4, 4, 5, 5 | 1 |
| wordnet_hypernym | 1024 … 131072, 160000 | 2, 3, 3, 4, 4, 5, 5, 6, 6 | 1 |
| dbpedia_l3 | 1024 … 131072, 240942 | 2, 3, 3, 4, 4, 5, 5, 6, 6 | 1 |

Runs from earlier grids (other sizes, and fixed depths of 3 and 4 layers) stay in `runs/` but are not in the
tables and plots.

Test RMSE: for ZINC, the RMSE of the predicted values. For classification, the RMSE between the predicted class probabilities
and the one-hot labels (√ of the multi-class Brier score). Accuracy, MAE, macro-F1 and loss are stored too.

```bash
# one job per dataset and depth regime, all in parallel; resubmit the same line to continue
sbatch --job-name=ss_ZINC_ln    sample_size_job.sh graph --datasets ZINC --depth ln
sbatch --job-name=ss_ZINC_fixed sample_size_job.sh graph --datasets ZINC --depth fixed
# ... likewise PATTERN, CLUSTER (graph), MNIST, CIFAR10 (vision), wordnet_hypernym, dbpedia_l3 (language)
python sample_size_sweep.py --modality vision --depth fixed --list   # planned runs only
python plot_sample_size.py                                           # regenerate all tables/plots
```

Output per dataset, in `results/sample_size/<modality>/<dataset>/`:
`<dataset>_excess_risk_ln_depth.{csv,png,pdf}` and `<dataset>_excess_risk_fixed_depth.{csv,png,pdf}`
(y-axis: excess risk = test RMSE), plus `runs/` (per-run JSON and `best.pt`) and `logs/`.
The table and plot are refreshed after every training size, so partial results can be viewed while the job runs.

### Results of the earlier sweep (seed 0, l_n depth, largest power-of-2 size; c = 0.001 not yet included)

All 412 runs finished (graph 156, vision 120, language 136). Test RMSE (lower is better), with
accuracy, or MAE for ZINC, in brackets:

| dataset (n) | Euclidean | hyperbolic c = 0.1 | hyperbolic c = 1 | hyperbolic c = 10 |
|---|---|---|---|---|
| ZINC (8192) | 0.934 (MAE 0.38) | **0.853** (MAE 0.36) | 0.942 (MAE 0.38) | 1.050 (MAE 0.42) |
| PATTERN (8192) | 0.441 (86.4) | 0.446 (86.2) | **0.437** (86.6) | 0.462 (85.0) |
| CLUSTER (8192) | **0.610** (72.4) | 0.612 (72.2) | 0.617 (71.6) | 0.610 (72.3) |
| MNIST (32768) | **0.164** (98.4) | 0.175 (98.2) | 0.181 (98.0) | 0.203 (97.3) |
| CIFAR10 (32768) | 0.588 (75.4) | **0.558** (78.0) | 0.581 (75.7) | 0.685 (65.3) |
| wordnet_hypernym (131072) | **0.296** (94.2) | 0.299 (94.0) | 0.300 (94.0) | 0.487 (86.1) |
| dbpedia_l3 (131072) | 0.352 (91.9) | 0.331 (92.7) | **0.322** (93.0) | 0.350 (91.8) |

* Hyperbolic with c = 0.1 or 1 matches Euclidean or beats it slightly. c = 10 is the worst setting
  almost everywhere, most clearly on wordnet_hypernym and CIFAR10.
* These are single-seed numbers, so differences of about 0.01 RMSE are within noise.
* The full curves over n are in `results/sample_size/<modality>/<dataset>/*_excess_risk_*_depth.{csv,png,pdf}`.

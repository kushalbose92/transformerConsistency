#!/bin/bash
# Graph Transformer (Euclidean vs hyperbolic) on ZINC, PATTERN, CLUSTER.
#   bash run_graph.sh                                    # all datasets x modes x seeds, sequentially
#   DATASETS=ZINC SEEDS=0 bash run_graph.sh              # subset
#   EXTRA="--full_graph" bash run_graph.sh               # attention over all node pairs
#   N_TRAINS="1000 2500 5000 full" bash run_graph.sh     # sample-size sweep (depth follows l_n)
#   LIST=1 bash run_graph.sh                             # list combinations
#   TASK_ID=3 bash run_graph.sh                          # run one combination (Slurm array)
SCRIPT=graph_transformer.py
MODALITY=graph
DATASETS=${DATASETS:-"ZINC PATTERN CLUSTER"}
source "$(dirname "$0")/scripts/sweep.sh"

#!/bin/bash
# Vision Transformer (Euclidean vs hyperbolic) on MNIST and CIFAR10.
#   python prepare_vision_data.py                        # once (needs internet)
#   bash run_vision.sh                                   # all datasets x modes x seeds, sequentially
#   DATASETS=CIFAR10 MODES=hyperbolic bash run_vision.sh
#   N_TRAINS="1000 5000 20000 full" bash run_vision.sh   # sample-size sweep (depth follows l_n)
#   LIST=1 bash run_vision.sh                                  # list combinations
#   TASK_ID=0 bash run_vision.sh                               # run one combination (Slurm array)
SCRIPT=vision_transformer.py
MODALITY=vision
DATASETS=${DATASETS:-"MNIST CIFAR10"}
source "$(dirname "$0")/scripts/sweep.sh"

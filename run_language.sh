#!/bin/bash
# Language Transformer (Euclidean vs hyperbolic) on hierarchical language datasets.
#   python prepare_language_data.py                      # once (needs internet)
#   bash run_language.sh                                 # all datasets x modes x seeds, sequentially
#   DATASETS="wordnet_mammal_hypernym" bash run_language.sh
#   N_TRAINS="2000 8000 32000 full" bash run_language.sh # sample-size sweep (depth follows l_n)
#   LIST=1 bash run_language.sh                                  # list combinations
#   TASK_ID=0 bash run_language.sh                               # run one combination (Slurm array)
SCRIPT=language_transformer.py
MODALITY=language
DATASETS=${DATASETS:-"wordnet_mammal_hypernym wordnet_hypernym wordnet_lexname dbpedia_l1 dbpedia_l2 dbpedia_l3"}
source "$(dirname "$0")/scripts/sweep.sh"

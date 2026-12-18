"""Single place for data locations. All data lives OUTSIDE the project, in the shared
datasets folder /scratch/work/bosek1/datasets (override with env TC_DATASETS).
Nothing is downloaded or cached inside the project folder.

    <datasets>/molecules/ZINC.pkl                     graph pickles (from design_choices_GT)
    <datasets>/SBMs/SBM_{PATTERN,CLUSTER}.pkl
    <datasets>/cache/transformer_consistency_graph/   processed graph tensors (built on first run)
    <datasets>/vision/                                MNIST, CIFAR10 (torchvision)
    <datasets>/language/<name>/                       prepared JSONL (prepare_language_data.py)
    <datasets>/nltk_data/                             WordNet corpus
    <datasets>/raw/                                   raw downloads (HF hub cache for DBpedia)
"""
import os

DATASETS_DIR = os.environ.get("TC_DATASETS", "/scratch/work/bosek1/datasets")
GRAPH_DIR = DATASETS_DIR
GRAPH_CACHE_DIR = os.path.join(DATASETS_DIR, "cache", "transformer_consistency_graph")
VISION_DIR = os.path.join(DATASETS_DIR, "vision")
LANGUAGE_DIR = os.path.join(DATASETS_DIR, "language")
NLTK_DIR = os.path.join(DATASETS_DIR, "nltk_data")
RAW_DIR = os.path.join(DATASETS_DIR, "raw")

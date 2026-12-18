"""Download MNIST and CIFAR10 (torchvision) into /scratch/work/bosek1/datasets/vision (hyptrans/paths.py). Run once on a node with internet."""
import argparse
import os

import torchvision

from hyptrans.paths import VISION_DIR

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", default=VISION_DIR)
    args = p.parse_args()
    os.makedirs(args.data_root, exist_ok=True)
    for cls in (torchvision.datasets.MNIST, torchvision.datasets.CIFAR10):
        for train in (True, False):
            ds = cls(args.data_root, train=train, download=True)
            print(cls.__name__, "train" if train else "test", len(ds))
    print("saved under", os.path.abspath(args.data_root))

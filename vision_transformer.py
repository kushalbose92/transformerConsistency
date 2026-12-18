"""
Vision Transformer (ViT, Euclidean | hyperbolic) on MNIST and CIFAR10.

Image -> non-overlapping p x p patches -> linear patch embedding (Euclidean, as the
pixels live in R^n) -> exp0 into the manifold. The [CLS] token and learned position
embeddings are combined with Mobius addition (hyperbolic) or + (Euclidean). The
encoder is the shared vanilla Transformer of hyptrans/layers.py. The [CLS] output
is mapped back with log0, followed by a Euclidean linear classifier and cross-entropy.

Validation = last `--val_size` images of a fixed random permutation of the official
training set; the official test set is used for testing.

    python prepare_vision_data.py                 # once, on a node with internet
    python vision_transformer.py --dataset CIFAR10 --mode hyperbolic
"""
import argparse
import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from hyptrans.layers import ManifoldTransformerEncoder, EuclideanHead
from hyptrans import train_utils as tu
from hyptrans.paths import VISION_DIR


DATASET_DEFAULTS = {
    "MNIST":   dict(epochs=50, batch_size=128, lr=1e-3, weight_decay=0.05, scheduler="cosine",
                    warmup_epochs=2, patch_size=4, val_size=5000, augment=False),
    "CIFAR10": dict(epochs=100, batch_size=128, lr=1e-3, weight_decay=0.05, scheduler="cosine",
                    warmup_epochs=5, patch_size=4, val_size=5000, augment=True),
}
STATS = {"MNIST": ((0.1307,), (0.3081,)),
         "CIFAR10": ((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))}
SHAPES = {"MNIST": (1, 28, 10), "CIFAR10": (3, 32, 10)}       # channels, side, classes


def get_datasets(name, root, augment, val_size, split_seed, download=False):
    import torchvision
    import torchvision.transforms as T
    cls = {"MNIST": torchvision.datasets.MNIST, "CIFAR10": torchvision.datasets.CIFAR10}[name]
    norm = T.Normalize(*STATS[name])
    side = SHAPES[name][1]
    plain = T.Compose([T.ToTensor(), norm])
    aug = T.Compose([T.RandomCrop(side, padding=4), T.RandomHorizontalFlip(), T.ToTensor(), norm]) if augment else plain
    train_aug = cls(root, train=True, transform=aug, download=download)
    train_plain = cls(root, train=True, transform=plain, download=download)
    test = cls(root, train=False, transform=plain, download=download)
    perm = torch.randperm(len(train_aug), generator=torch.Generator().manual_seed(split_seed)).tolist()
    return train_aug, Subset(train_plain, perm[-val_size:]), test, perm[:-val_size]


class VisionTransformer(nn.Module):
    def __init__(self, args, in_ch, side, n_classes):
        super().__init__()
        assert side % args.patch_size == 0, "image side must be divisible by patch size"
        m = self.manifold = tu.make_manifold(args)
        d = args.d_model
        self.n_patches = (side // args.patch_size) ** 2
        self.patch_embed = nn.Conv2d(in_ch, d, kernel_size=args.patch_size, stride=args.patch_size)
        tu.init_input_linear(self.patch_embed.weight)
        nn.init.zeros_(self.patch_embed.bias)
        self.cls_token = nn.Parameter(torch.empty(1, 1, d))
        self.pos_embed = nn.Parameter(torch.empty(1, self.n_patches + 1, d))
        tu.init_embedding(self.cls_token)
        tu.init_embedding(self.pos_embed)
        self.encoder = ManifoldTransformerEncoder(m, **tu.encoder_kwargs(args))
        self.pool = args.pool
        self.head = EuclideanHead(d, nn.Linear(d, n_classes), args.head_norm)

    def forward(self, img):
        m = self.manifold
        x = self.patch_embed(img).flatten(2).transpose(1, 2)           # (B, P, d) tangent vectors
        x = torch.cat([self.cls_token.expand(x.shape[0], -1, -1), x], dim=1)
        h = m.add(m.expmap0(x), m.expmap0(self.pos_embed))             # tokens (+) positions
        h = self.encoder(h)
        if self.pool == "cls":
            h = h[:, 0]
        else:
            h = m.pool(h[:, 1:], torch.ones(h.shape[0], h.shape[1] - 1, dtype=torch.bool, device=h.device))
        return self.head(m.logmap0(h))                                # Euclidean classifier


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", choices=list(DATASET_DEFAULTS), required=True)
    p.add_argument("--data_root", default=VISION_DIR)
    p.add_argument("--download", action="store_true")
    p.add_argument("--patch_size", type=int, default=None)
    p.add_argument("--val_size", type=int, default=None)
    p.add_argument("--pool", choices=["cls", "mean"], default="cls")
    p.add_argument("--no_augment", dest="augment", action="store_false", default=None)
    tu.add_common_args(p)
    args = tu.apply_ckpt_args(p.parse_args())
    tu.fill_defaults(args, DATASET_DEFAULTS[args.dataset])
    tu.set_seed(args.seed)
    device = args.device = tu.get_device(args.device)

    train_full, val_set, test_set, train_pool = get_datasets(
        args.dataset, args.data_root, args.augment, args.val_size, args.split_seed, args.download)
    keep = tu.subsample_indices(len(train_pool), args.n_train, args.split_seed)
    train_set = Subset(train_full, [train_pool[i] for i in keep])
    val_set = Subset(val_set, tu.val_subset(len(val_set), args))
    tu.resolve_depth(args, len(train_set))

    loader = lambda ds, shuffle: DataLoader(ds, batch_size=args.batch_size, shuffle=shuffle,
                                            num_workers=args.num_workers, pin_memory=device.type == "cuda",
                                            persistent_workers=args.num_workers > 0, drop_last=False)
    train_loader, val_loader, test_loader = loader(train_set, True), loader(val_set, False), loader(test_set, False)

    in_ch, side, n_classes = SHAPES[args.dataset]
    model = VisionTransformer(args, in_ch, side, n_classes).to(device)
    n_params = tu.count_params(model)
    tu.describe_run(args, n_params)
    print("patch={} -> {} tokens (+CLS) | augment={} | pool={} | val={} test={}".format(
        args.patch_size, model.n_patches, args.augment, args.pool, len(val_set), len(test_set)))

    def train_step(model, batch):
        x, y = batch[0].to(device, non_blocking=True), batch[1].to(device, non_blocking=True)
        return F.cross_entropy(model(x), y), y.shape[0]

    @torch.no_grad()
    def evaluate(model, loader):
        model.eval()
        loss, correct, n, sq = 0.0, 0, 0, 0.0
        for i, (x, y) in enumerate(loader):
            if args.max_batches is not None and i >= args.max_batches:
                break
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            out = model(x)
            loss += F.cross_entropy(out, y, reduction="sum").item()
            correct += (out.argmax(-1) == y).sum().item()
            sq += tu.prob_rmse(out, y) ** 2 * y.shape[0]
            n += y.shape[0]
        return {"loss": loss / n, "acc": 100.0 * correct / n, "rmse": math.sqrt(sq / n)}

    best, history, total = tu.fit(model, train_loader, val_loader, test_loader, train_step, evaluate, args,
                                  metric="acc", higher_is_better=True, modality="vision")
    path = tu.save_results(args, "vision", best, history, total, n_params)
    print("FINAL {} {} n={} | best epoch {} | val acc {:.2f} | test acc {:.2f} | test rmse {:.4f} | {:.0f}s | -> {}".format(
        args.dataset, tu.setting_name(args), args.n_train_effective, best["epoch"], best["val"], best["test"],
        best["test_all"]["rmse"], total, path))


if __name__ == "__main__":
    main()

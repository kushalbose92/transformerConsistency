"""
Graph Transformer (Euclidean | hyperbolic) on ZINC (graph regression),
SBM_PATTERN and SBM_CLUSTER (node classification).

Follows the protocol of Dwivedi & Bresson's Graph Transformer (code reused from
../design_choices_GT): the same pickled DGL datasets and splits, Laplacian
positional encodings with random sign flips, attention restricted to the graph
adjacency (sparse) or all node pairs (--full_graph), MLP readout, L1 loss on
ZINC, class-weighted cross-entropy plus weighted accuracy on the SBMs, and
ReduceLROnPlateau with early stop at min_lr.

Inside the encoder all operations are Euclidean or hyperbolic (Poincare ball;
see hyptrans/manifolds.py). Node features enter via exp0 and leave via log0
before the Euclidean readout and loss. Bond / edge types become a per-head
additive bias on the attention scores in both modes.

    python graph_transformer.py --dataset ZINC --mode hyperbolic
"""
import argparse
import io
import os
import pickle
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset

from hyptrans.layers import ManifoldTransformerEncoder, MLPReadout, EuclideanHead
from hyptrans import train_utils as tu
from hyptrans.paths import GRAPH_DIR, GRAPH_CACHE_DIR

PICKLES = {"ZINC": "molecules/ZINC.pkl",                # relative to GRAPH_DIR (hyptrans/paths.py)
           "PATTERN": "SBMs/SBM_PATTERN.pkl",
           "CLUSTER": "SBMs/SBM_CLUSTER.pkl"}

DATASET_DEFAULTS = {
    # Graph Transformer (Dwivedi & Bresson) protocol, cf. ../design_choices_GT/configs
    "ZINC":    dict(epochs=1000, batch_size=128, lr=7e-4, weight_decay=0.0, scheduler="plateau",
                    lr_patience=15, warmup_epochs=0, pe_dim=8, dropout=0.0),
    "PATTERN": dict(epochs=500, batch_size=32, lr=5e-4, weight_decay=0.0, scheduler="plateau",
                    lr_patience=10, warmup_epochs=0, pe_dim=2, dropout=0.0),
    "CLUSTER": dict(epochs=500, batch_size=32, lr=5e-4, weight_decay=0.0, scheduler="plateau",
                    lr_patience=10, warmup_epochs=0, pe_dim=2, dropout=0.0),
}


# =============================================================================
# data: pickled DGL datasets -> compact cached tensors -> dense padded batches
# =============================================================================
class _PickledSplit:
    """Stands in for data.molecules.MoleculeDGL / data.SBMs.load_SBMsDataSetDGL so that
    the pickles of ../design_choices_GT load without importing that repository."""


class _DotDict(dict):
    """Stands in for the DotDict (dict subclass) of the SBM preparation script."""
    def __getattr__(self, key):
        if key.startswith("__"):
            raise AttributeError(key)
        try:
            return self[key]
        except KeyError:
            raise AttributeError(key)


class _Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.startswith("data.") and name in ("MoleculeDGL", "load_SBMsDataSetDGL"):
            return _PickledSplit
        if name == "DotDict":
            return _DotDict
        return super().find_class(module, name)


def laplacian_pe(n, src, dst, k):
    """Eigenvectors 1..k of the sym-normalised Laplacian (same as ../design_choices_GT/data/*.py),
    zero-padded when n <= k."""
    A = np.zeros((n, n))
    A[src, dst] = 1.0
    deg = A.sum(0).clip(1)                       # in-degree, as in the GT code
    Dm = np.diag(deg ** -0.5)
    L = np.eye(n) - Dm @ A @ Dm
    w, V = np.linalg.eigh(L)
    V = V[:, np.argsort(w)][:, 1:k + 1]
    if V.shape[1] < k:
        V = np.pad(V, ((0, 0), (0, k - V.shape[1])))
    return V.astype(np.float32)


def build_cache(name, data_root, pe_dim, cache_dir):
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, "{}_pe{}_v2.pt".format(name, pe_dim))
    if os.path.isfile(path):
        return torch.load(path, weights_only=False)
    t0 = time.time()
    pkl = os.path.join(data_root, PICKLES[name])
    print("[data] reading {} (first run only; result cached in {})".format(pkl, path), flush=True)
    with open(pkl, "rb") as f:
        raw = _Unpickler(f).load()
    out = {}
    for split, obj in zip(["train", "val", "test"], raw[:3]):
        graphs = obj.graph_lists
        labels = obj.graph_labels if name == "ZINC" else obj.node_labels
        xs, pes, eis, ets, ys, nptr, eptr = [], [], [], [], [], [0], [0]
        for g, y in zip(graphs, labels):
            n = g.num_nodes()
            src, dst = (t.numpy() for t in g.edges())
            x = g.ndata["feat"].long().view(n, -1)[:, 0]
            if name == "ZINC":
                et = g.edata["feat"].long().view(-1) + 1          # bond types -> 1..num_bond_type
            else:
                et = torch.ones(len(src), dtype=torch.long)       # SBM: unlabeled edges
            xs.append(x)
            pes.append(torch.from_numpy(laplacian_pe(n, src, dst, pe_dim)))
            eis.append(torch.from_numpy(np.stack([src, dst])).long())
            ets.append(et)
            ys.append(torch.as_tensor(y).float().view(1) if name == "ZINC" else torch.as_tensor(y).long().view(-1))
            nptr.append(nptr[-1] + n)
            eptr.append(eptr[-1] + len(src))
        # compact storage (cast back to long per graph in GraphSplit.__getitem__)
        assert max(np.diff(nptr)) < 2 ** 15 and max(int(x.max()) for x in xs) < 2 ** 15, "int16 overflow"
        out[split] = {"x": torch.cat(xs).to(torch.int16), "pe": torch.cat(pes),
                      "ei": torch.cat(eis, 1).to(torch.int16), "et": torch.cat(ets).to(torch.int8),
                      "y": torch.cat(ys), "nptr": torch.tensor(nptr), "eptr": torch.tensor(eptr)}
        print("[data] {} {}: {} graphs".format(name, split, len(graphs)), flush=True)
    del raw
    torch.save(out, path)
    print("[data] cache built in {:.0f}s".format(time.time() - t0), flush=True)
    return out


class GraphSplit(Dataset):
    def __init__(self, d, graph_level):
        self.d, self.graph_level = d, graph_level

    def __len__(self):
        return len(self.d["nptr"]) - 1

    def __getitem__(self, i):
        d = self.d
        n0, n1 = d["nptr"][i].item(), d["nptr"][i + 1].item()
        e0, e1 = d["eptr"][i].item(), d["eptr"][i + 1].item()
        y = d["y"][i:i + 1] if self.graph_level else d["y"][n0:n1]
        return d["x"][n0:n1].long(), d["pe"][n0:n1], d["ei"][:, e0:e1].long(), d["et"][e0:e1].long(), y


def make_collate(full_graph, self_type, graph_level):
    def collate(samples):
        B = len(samples)
        N = max(s[0].shape[0] for s in samples)
        k = samples[0][1].shape[1]
        x = torch.zeros(B, N, dtype=torch.long)
        pe = torch.zeros(B, N, k)
        mask = torch.zeros(B, N, dtype=torch.bool)
        etype = torch.zeros(B, N, N, dtype=torch.long)          # 0 = no edge
        ys = []
        for b, (xi, pei, ei, et, y) in enumerate(samples):
            n = xi.shape[0]
            x[b, :n], pe[b, :n], mask[b, :n] = xi, pei, True
            etype[b, ei[0], ei[1]] = et
            ys.append(y)
        diag = torch.arange(N)
        etype[:, diag, diag] = self_type                         # self loops (also on padding -> no empty rows)
        if full_graph:
            adj = (mask[:, :, None] & mask[:, None, :]) | (etype == self_type)
        else:
            adj = etype > 0
        if graph_level:
            y = torch.cat(ys)
        else:
            y = torch.full((B, N), -1, dtype=torch.long)
            for b, yi in enumerate(ys):
                y[b, :len(yi)] = yi
        return {"x": x, "pe": pe, "mask": mask, "adj": adj, "etype": etype, "y": y}
    return collate


# =============================================================================
# model
# =============================================================================
class GraphTransformer(nn.Module):
    def __init__(self, args, n_node_types, n_edge_types, out_dim, graph_level):
        super().__init__()
        m = self.manifold = tu.make_manifold(args)
        d = args.d_model
        self.graph_level = graph_level
        self.node_emb = nn.Embedding(n_node_types, d)
        tu.init_embedding(self.node_emb.weight)
        self.pe_lin = nn.Linear(args.pe_dim, d) if args.pe_dim > 0 else None
        # edge types: 0 = none (full-graph mode), 1..T = edge/bond types, T+1 = self loop
        self.edge_bias = nn.Embedding(n_edge_types + 2, args.n_heads) if args.edge_bias else None
        if self.edge_bias is not None:
            nn.init.zeros_(self.edge_bias.weight)
        self.encoder = ManifoldTransformerEncoder(m, **tu.encoder_kwargs(args))
        self.readout = EuclideanHead(d, MLPReadout(d, out_dim), args.head_norm)

    def forward(self, batch):
        m = self.manifold
        h = m.expmap0(self.node_emb(batch["x"]))
        if self.pe_lin is not None:
            h = m.add(h, m.expmap0(self.pe_lin(batch["pe"])))
        bias = None if self.edge_bias is None else self.edge_bias(batch["etype"]).permute(0, 3, 1, 2)
        h = self.encoder(h, batch["adj"].unsqueeze(1), bias)
        if self.graph_level:
            h = m.pool(h, batch["mask"])                  # mean / gyromidpoint readout
        return self.readout(m.logmap0(h))                 # Euclidean head


# =============================================================================
# losses / metrics (Euclidean)
# =============================================================================
def weighted_ce(scores, labels, n_classes):
    """Class-weighted CE of the Graph Transformer SBM code: w_c = (V - |c|)/V for present classes."""
    V = labels.numel()
    sizes = torch.bincount(labels, minlength=n_classes).float()
    w = (V - sizes) / V * (sizes > 0).float()
    return F.cross_entropy(scores, labels, weight=w)


def weighted_accuracy(pred, labels, n_classes):
    """Mean per-class recall in % (accuracy_SBM of benchmarking-gnns), over the whole split."""
    accs = []
    for c in range(n_classes):
        sel = labels == c
        if sel.any():
            accs.append((pred[sel] == c).float().mean().item())
    return 100.0 * float(np.mean(accs))


def to_device(batch, device):
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", choices=list(PICKLES), required=True)
    p.add_argument("--data_root", default=GRAPH_DIR)
    p.add_argument("--cache_dir", default=GRAPH_CACHE_DIR)
    p.add_argument("--pe_dim", type=int, default=None, help="Laplacian PE dimension (0 = none)")
    p.add_argument("--full_graph", action="store_true", help="attend over all node pairs (default: adjacency)")
    p.add_argument("--no_edge_bias", dest="edge_bias", action="store_false")
    p.add_argument("--no_sign_flip", dest="sign_flip", action="store_false")
    tu.add_common_args(p)
    args = tu.apply_ckpt_args(p.parse_args())
    tu.fill_defaults(args, DATASET_DEFAULTS[args.dataset])
    tu.set_seed(args.seed)
    device = args.device = tu.get_device(args.device)

    graph_level = args.dataset == "ZINC"
    data = build_cache(args.dataset, args.data_root, args.pe_dim, args.cache_dir)
    splits = {s: GraphSplit(data[s], graph_level) for s in ("train", "val", "test")}
    train_idx = tu.subsample_indices(len(splits["train"]), args.n_train, args.split_seed)
    splits["train"] = Subset(splits["train"], train_idx)
    splits["val"] = Subset(splits["val"], tu.val_subset(len(splits["val"]), args))
    tu.resolve_depth(args, len(train_idx))

    n_node_types = int(max(data[s]["x"].max() for s in data)) + 1
    n_edge_types = int(max(data[s]["et"].max() for s in data))
    n_classes = 1 if graph_level else int(data["train"]["y"].max()) + 1
    collate = make_collate(args.full_graph, n_edge_types + 1, graph_level)
    loader = lambda ds, shuffle: DataLoader(ds, batch_size=args.batch_size, shuffle=shuffle, collate_fn=collate,
                                            num_workers=args.num_workers, pin_memory=device.type == "cuda",
                                            persistent_workers=args.num_workers > 0)
    train_loader = loader(splits["train"], True)
    val_loader, test_loader = loader(splits["val"], False), loader(splits["test"], False)

    model = GraphTransformer(args, n_node_types, n_edge_types, n_classes, graph_level).to(device)
    n_params = tu.count_params(model)
    tu.describe_run(args, n_params)
    print("node types={} edge types={} classes/out={} pe_dim={} full_graph={} edge_bias={}".format(
        n_node_types, n_edge_types, n_classes, args.pe_dim, args.full_graph, args.edge_bias))

    def train_step(model, batch):
        batch = to_device(batch, device)
        if args.sign_flip and args.pe_dim > 0:
            sign = torch.randint(0, 2, (batch["pe"].shape[0], 1, args.pe_dim), device=device) * 2 - 1
            batch["pe"] = batch["pe"] * sign
        out = model(batch)
        if graph_level:
            return F.l1_loss(out, batch["y"].view(-1, 1)), out.shape[0]
        valid = batch["y"] >= 0
        return weighted_ce(out[valid], batch["y"][valid], n_classes), out.shape[0]

    @torch.no_grad()
    def evaluate(model, loader):
        model.eval()
        outs, ys = [], []
        for i, batch in enumerate(loader):
            if args.max_batches is not None and i >= args.max_batches:
                break
            batch = to_device(batch, device)
            out = model(batch)
            if graph_level:
                outs.append(out.view(-1)), ys.append(batch["y"].view(-1))
            else:
                valid = batch["y"] >= 0
                outs.append(out[valid]), ys.append(batch["y"][valid])
        out, y = torch.cat(outs), torch.cat(ys)
        if graph_level:
            mae = F.l1_loss(out, y).item()
            return {"loss": mae, "mae": mae, "rmse": F.mse_loss(out, y).sqrt().item()}
        return {"loss": weighted_ce(out, y, n_classes).item(),
                "acc": weighted_accuracy(out.argmax(-1), y, n_classes), "rmse": tu.prob_rmse(out, y)}

    metric, hib = ("mae", False) if graph_level else ("acc", True)
    best, history, total = tu.fit(model, train_loader, val_loader, test_loader, train_step, evaluate, args,
                                  metric=metric, higher_is_better=hib, modality="graph")
    path = tu.save_results(args, "graph", best, history, total, n_params)
    print("FINAL {} {} n={} | best epoch {} | val {} {:.4f} | test {} {:.4f} | test rmse {:.4f} | {:.0f}s | -> {}".format(
        args.dataset, tu.setting_name(args), args.n_train_effective, best["epoch"], metric, best["val"], metric,
        best["test"], best["test_all"]["rmse"], total, path))


if __name__ == "__main__":
    main()

"""
Language Transformer (BERT-style encoder, Euclidean | hyperbolic) for hierarchical
language tasks (prepared by prepare_language_data.py):

  wordnet_lexname          WordNet noun gloss -> supersense (26 classes)
  wordnet_hypernym         (hyponym gloss, candidate gloss) -> is-ancestor (binary)
  wordnet_mammal_hypernym  same on the mammal subtree
  dbpedia_l1|l2|l3         DBpedia abstract -> level-1/2/3 ontology class (9/70/219)

Word-level tokenizer with a vocabulary built from the training split. Token, learned
position and (for pairs) segment embeddings are tangent vectors at the origin, mapped
with exp0 and combined by Mobius addition (hyperbolic) or + (Euclidean). The [CLS]
representation is mapped back with log0 and classified by a Euclidean linear layer
with cross-entropy.

    python language_transformer.py --dataset wordnet_hypernym --mode hyperbolic
"""
import argparse
import json
import os
import re
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from hyptrans.layers import ManifoldTransformerEncoder, EuclideanHead
from hyptrans import train_utils as tu
from hyptrans.paths import LANGUAGE_DIR


# dataset name -> (folder, label key)
DATASETS = {
    "wordnet_lexname": ("wordnet_lexname", "label"),
    "wordnet_hypernym": ("wordnet_hypernym", "label"),
    "wordnet_mammal_hypernym": ("wordnet_mammal_hypernym", "label"),
    "dbpedia_l1": ("dbpedia", "l1"),
    "dbpedia_l2": ("dbpedia", "l2"),
    "dbpedia_l3": ("dbpedia", "l3"),
}
_base = dict(batch_size=128, lr=5e-4, weight_decay=0.01, scheduler="cosine", warmup_epochs=1,
             min_freq=2, max_vocab=30000)
DATASET_DEFAULTS = {
    "wordnet_lexname": dict(_base, epochs=50, max_len=64),
    "wordnet_hypernym": dict(_base, epochs=30, max_len=96, batch_size=256),
    "wordnet_mammal_hypernym": dict(_base, epochs=100, max_len=96, batch_size=64, min_freq=1),
    "dbpedia_l1": dict(_base, epochs=15, max_len=128),
    "dbpedia_l2": dict(_base, epochs=15, max_len=128),
    "dbpedia_l3": dict(_base, epochs=15, max_len=128),
}

PAD, UNK, CLS, SEP = 0, 1, 2, 3
_TOKEN_RE = re.compile(r"[a-z0-9]+|[^\sa-z0-9]")


def tokenize(text):
    return _TOKEN_RE.findall(str(text).lower())


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


class Vocab:
    def __init__(self, token_lists, min_freq, max_size):
        cnt = Counter(t for toks in token_lists for t in toks)
        words = [w for w, c in cnt.most_common() if c >= min_freq][:max_size - 4]
        self.itos = ["[PAD]", "[UNK]", "[CLS]", "[SEP]"] + words
        self.stoi = {w: i for i, w in enumerate(self.itos)}

    def __len__(self):
        return len(self.itos)

    def ids(self, toks):
        return [self.stoi.get(t, UNK) for t in toks]


def encode(a, b, max_len):
    """[CLS] a [SEP] (b [SEP]); truncation of the longer side first."""
    if b is None:
        a = a[:max_len - 2]
        return [CLS] + a + [SEP], [0] * (len(a) + 2)
    a, b = list(a), list(b)
    while len(a) + len(b) > max_len - 3:
        (a if len(a) >= len(b) else b).pop()
    return [CLS] + a + [SEP] + b + [SEP], [0] * (len(a) + 2) + [1] * (len(b) + 1)


class TextDataset(Dataset):
    def __init__(self, rows, vocab, label_index, label_key, pair, max_len, tokens=None):
        self.items = []
        for i, r in enumerate(rows):
            if pair:
                ta, tb = tokens[i] if tokens else (tokenize(r["text_a"]), tokenize(r["text_b"]))
                ids, seg = encode(vocab.ids(ta), vocab.ids(tb), max_len)
            else:
                ta = tokens[i] if tokens else tokenize(r["text"])
                ids, seg = encode(vocab.ids(ta), None, max_len)
            self.items.append((torch.tensor(ids), torch.tensor(seg), label_index[r[label_key]]))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def collate(samples):
    ids, seg, y = zip(*samples)
    N = max(len(x) for x in ids)
    B = len(ids)
    out_ids = torch.full((B, N), PAD, dtype=torch.long)
    out_seg = torch.zeros(B, N, dtype=torch.long)
    for b in range(B):
        out_ids[b, :len(ids[b])] = ids[b]
        out_seg[b, :len(seg[b])] = seg[b]
    return out_ids, out_seg, torch.tensor(y)


class LanguageTransformer(nn.Module):
    def __init__(self, args, vocab_size, n_classes, pair):
        super().__init__()
        m = self.manifold = tu.make_manifold(args)
        d = args.d_model
        self.tok_emb = nn.Embedding(vocab_size, d, padding_idx=PAD)
        self.pos_emb = nn.Embedding(args.max_len, d)
        self.seg_emb = nn.Embedding(2, d) if pair else None
        for e in (self.tok_emb, self.pos_emb, self.seg_emb):
            if e is not None:
                tu.init_embedding(e.weight)
        with torch.no_grad():
            self.tok_emb.weight[PAD].zero_()
        self.encoder = ManifoldTransformerEncoder(m, **tu.encoder_kwargs(args))
        self.pool = args.pool
        self.drop = nn.Dropout(args.dropout)
        self.head = EuclideanHead(d, nn.Linear(d, n_classes), args.head_norm)

    def forward(self, ids, seg):
        m = self.manifold
        valid = ids != PAD
        pos = torch.arange(ids.shape[1], device=ids.device)
        h = m.add(m.expmap0(self.tok_emb(ids)), m.expmap0(self.pos_emb(pos)).unsqueeze(0))
        if self.seg_emb is not None:
            h = m.add(h, m.expmap0(self.seg_emb(seg)))
        h = self.encoder(h, attn_mask=valid[:, None, None, :])       # key padding mask
        h = h[:, 0] if self.pool == "cls" else m.pool(h, valid)
        return self.head.head(self.drop(self.head.norm(m.logmap0(h))))                     # Euclidean classifier


def macro_f1(pred, y, n_classes):
    f1s = []
    for c in range(n_classes):
        tp = ((pred == c) & (y == c)).sum()
        fp = ((pred == c) & (y != c)).sum()
        fn = ((pred != c) & (y == c)).sum()
        if tp + fp + fn > 0:
            f1s.append(2 * tp / (2 * tp + fp + fn))
    return 100.0 * float(np.mean(f1s))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", choices=list(DATASETS), required=True)
    p.add_argument("--data_root", default=LANGUAGE_DIR)
    p.add_argument("--max_len", type=int, default=None)
    p.add_argument("--min_freq", type=int, default=None)
    p.add_argument("--max_vocab", type=int, default=None)
    p.add_argument("--pool", choices=["cls", "mean"], default="cls")
    tu.add_common_args(p)
    args = tu.apply_ckpt_args(p.parse_args())
    tu.fill_defaults(args, DATASET_DEFAULTS[args.dataset])
    tu.set_seed(args.seed)
    device = args.device = tu.get_device(args.device)

    folder, label_key = DATASETS[args.dataset]
    ddir = os.path.join(args.data_root, folder)
    if not os.path.isfile(os.path.join(ddir, "train.jsonl")):
        raise FileNotFoundError("{} missing: run prepare_language_data.py first".format(ddir))
    rows = {s: read_jsonl(os.path.join(ddir, s + ".jsonl")) for s in ("train", "val", "test")}
    keep = tu.subsample_indices(len(rows["train"]), args.n_train, args.split_seed)
    rows["train"] = [rows["train"][i] for i in keep]
    rows["val"] = [rows["val"][i] for i in tu.val_subset(len(rows["val"]), args)]
    tu.resolve_depth(args, len(rows["train"]))

    pair = "text_a" in rows["train"][0]
    labels = sorted({r[label_key] for s in rows.values() for r in s}, key=str)
    label_index = {l: i for i, l in enumerate(labels)}
    train_tokens = [(tokenize(r["text_a"]), tokenize(r["text_b"])) if pair else tokenize(r["text"])
                    for r in rows["train"]]
    vocab = Vocab([t for pr in train_tokens for t in (pr if pair else [pr])], args.min_freq, args.max_vocab)
    ds = {"train": TextDataset(rows["train"], vocab, label_index, label_key, pair, args.max_len, train_tokens)}
    for s in ("val", "test"):
        ds[s] = TextDataset(rows[s], vocab, label_index, label_key, pair, args.max_len)
    del rows, train_tokens

    loader = lambda d, shuffle: DataLoader(d, batch_size=args.batch_size, shuffle=shuffle, collate_fn=collate,
                                           num_workers=args.num_workers, pin_memory=device.type == "cuda",
                                           persistent_workers=args.num_workers > 0)
    train_loader, val_loader, test_loader = loader(ds["train"], True), loader(ds["val"], False), loader(ds["test"], False)

    n_classes = len(labels)
    model = LanguageTransformer(args, len(vocab), n_classes, pair).to(device)
    n_params = tu.count_params(model)
    tu.describe_run(args, n_params)
    print("task={} | vocab={} | classes={} | max_len={} | pool={} | val={} test={}".format(
        "pair" if pair else "single", len(vocab), n_classes, args.max_len, args.pool, len(ds["val"]), len(ds["test"])))

    def train_step(model, batch):
        ids, seg, y = (t.to(device, non_blocking=True) for t in batch)
        return F.cross_entropy(model(ids, seg), y), y.shape[0]

    @torch.no_grad()
    def evaluate(model, loader):
        model.eval()
        loss, preds, ys, sq = 0.0, [], [], 0.0
        for i, batch in enumerate(loader):
            if args.max_batches is not None and i >= args.max_batches:
                break
            ids, seg, y = (t.to(device, non_blocking=True) for t in batch)
            out = model(ids, seg)
            loss += F.cross_entropy(out, y, reduction="sum").item()
            sq += tu.prob_rmse(out, y) ** 2 * y.shape[0]
            preds.append(out.argmax(-1).cpu()), ys.append(y.cpu())
        pred, y = torch.cat(preds).numpy(), torch.cat(ys).numpy()
        return {"loss": loss / len(y), "acc": 100.0 * float((pred == y).mean()),
                "macro_f1": macro_f1(pred, y, n_classes), "rmse": (sq / len(y)) ** 0.5}

    best, history, total = tu.fit(model, train_loader, val_loader, test_loader, train_step, evaluate, args,
                                  metric="acc", higher_is_better=True, modality="language")
    path = tu.save_results(args, "language", best, history, total, n_params,
                           extra={"vocab_size": len(vocab), "labels": [str(l) for l in labels]})
    print("FINAL {} {} n={} | best epoch {} | val acc {:.2f} | test acc {:.2f} (macro-F1 {:.2f}) | test rmse {:.4f} | {:.0f}s | -> {}".format(
        args.dataset, tu.setting_name(args), args.n_train_effective, best["epoch"], best["val"], best["test"],
        best["test_all"]["macro_f1"], best["test_all"]["rmse"], total, path))


if __name__ == "__main__":
    main()

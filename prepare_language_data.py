"""
Build the hierarchical language datasets as JSONL files (run once, needs internet).

WordNet noun hierarchy (Princeton WordNet 3.0 via nltk), each synset rendered as text
"lemma1, lemma2: definition":

  wordnet_lexname          single text  -> noun supersense / lexicographer file
                           (26 top-level categories: noun.animal, noun.artifact, ...)
  wordnet_hypernym         text pair (hyponym, candidate) -> 1 if the candidate is an
                           ancestor in the transitive closure of the noun hierarchy
                           (hypernym + instance-hypernym edges, ~743k pairs, the
                           Poincare-embedding "noun closure"); balanced negatives:
                           half reversed pairs (v, u), half random non-ancestors.
                           Positives subsampled to --max_pos.
  wordnet_mammal_hypernym  same, restricted to the mammal.n.01 subtree (all pairs)

DBpedia hierarchical text classification (DeveloperOats/DBPedia_Classes on the HF hub,
Wikipedia abstracts with a 3-level ontology; 9 / 70 / 219 classes):

  dbpedia                  -> trained as dbpedia_l1, dbpedia_l2, dbpedia_l3

Output (shared datasets folder, see hyptrans/paths.py; nothing is written to the project):
  /scratch/work/bosek1/datasets/language/<name>/{train,val,test}.jsonl + meta.json
  /scratch/work/bosek1/datasets/nltk_data (WordNet), /scratch/work/bosek1/datasets/raw (DBpedia CSVs)
"""
import argparse
import json
import os
import random
from collections import Counter

from hyptrans.paths import LANGUAGE_DIR, NLTK_DIR, RAW_DIR


def write_split(out_dir, name, rows):
    with open(os.path.join(out_dir, name + ".jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def split_rows(rows, seed, frac=(0.8, 0.1, 0.1)):
    rng = random.Random(seed)
    rows = rows[:]
    rng.shuffle(rows)
    n = len(rows)
    a, b = int(frac[0] * n), int((frac[0] + frac[1]) * n)
    return rows[:a], rows[a:b], rows[b:]


def save(root, name, train, val, test, meta):
    out = os.path.join(root, name)
    os.makedirs(out, exist_ok=True)
    for s, rows in (("train", train), ("val", val), ("test", test)):
        write_split(out, s, rows)
    meta.update({"n_train": len(train), "n_val": len(val), "n_test": len(test)})
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print("[{}] train/val/test = {}/{}/{}".format(name, len(train), len(val), len(test)))


# ------------------------------------------------------------------- WordNet
def load_wordnet(nltk_dir):
    import nltk
    nltk.data.path.insert(0, nltk_dir)
    try:
        from nltk.corpus import wordnet as wn
        wn.ensure_loaded()
    except LookupError:
        nltk.download("wordnet", download_dir=nltk_dir, quiet=True)
        from nltk.corpus import wordnet as wn
        wn.ensure_loaded()
    return wn


def synset_text(s, max_lemmas=3):
    lemmas = [l.name().replace("_", " ") for l in s.lemmas()][:max_lemmas]
    return "{}: {}".format(", ".join(lemmas), s.definition())


def noun_closure(wn):
    nouns = list(wn.all_synsets("n"))
    anc = {s: set(s.closure(lambda t: t.hypernyms() + t.instance_hypernyms())) for s in nouns}
    return nouns, anc


def pair_rows(pos_pairs, nodes, anc, rng, text):
    """Balanced: every positive (u, v) gets one negative, alternately reversed / random."""
    rows = []
    nodes = list(nodes)
    for i, (u, v) in enumerate(pos_pairs):
        rows.append({"text_a": text[u], "text_b": text[v], "label": 1})
        if i % 2 == 0:
            rows.append({"text_a": text[v], "text_b": text[u], "label": 0, "neg": "reversed"})
        else:
            while True:
                w = rng.choice(nodes)
                if w is not u and w not in anc[u]:
                    break
            rows.append({"text_a": text[u], "text_b": text[w], "label": 0, "neg": "random"})
    return rows


def build_wordnet(root, nltk_dir, max_pos, seed):
    wn = load_wordnet(nltk_dir)
    nouns, anc = noun_closure(wn)
    text = {s: synset_text(s) for s in nouns}
    print("WordNet nouns: {} synsets, {} closure pairs".format(len(nouns), sum(len(a) for a in anc.values())))

    # 1) supersense classification
    rows = [{"text": text[s], "label": s.lexname(), "synset": s.name()} for s in nouns]
    labels = sorted(Counter(r["label"] for r in rows))
    tr, va, te = split_rows(rows, seed)
    save(root, "wordnet_lexname", tr, va, te,
         {"task": "single", "labels": labels, "source": "WordNet 3.0 noun synsets (nltk)"})

    # 2) hypernymy over the full noun closure
    rng = random.Random(seed)
    pos = [(u, v) for u in nouns for v in anc[u]]
    rng.shuffle(pos)
    pos = pos[:max_pos] if max_pos else pos
    rows = pair_rows(pos, nouns, anc, rng, text)
    tr, va, te = split_rows(rows, seed)
    save(root, "wordnet_hypernym", tr, va, te,
         {"task": "pair", "labels": [0, 1], "n_positive_pairs": len(pos),
          "source": "WordNet 3.0 noun transitive closure (hypernym + instance hypernym)"})

    # 3) mammal subtree (classic Poincare-embedding benchmark)
    root_syn = wn.synset("mammal.n.01")
    sub = [s for s in nouns if s is root_syn or root_syn in anc[s]]
    subset = set(sub)
    anc_sub = {s: anc[s] & subset for s in sub}
    pos = [(u, v) for u in sub for v in anc_sub[u]]
    rng = random.Random(seed)
    rng.shuffle(pos)
    rows = pair_rows(pos, sub, anc_sub, rng, text)
    tr, va, te = split_rows(rows, seed)
    save(root, "wordnet_mammal_hypernym", tr, va, te,
         {"task": "pair", "labels": [0, 1], "n_nodes": len(sub), "n_positive_pairs": len(pos),
          "source": "WordNet 3.0 mammal.n.01 subtree closure"})


# ------------------------------------------------------------------- DBpedia
def build_dbpedia(root, raw_dir):
    import pandas as pd
    from huggingface_hub import hf_hub_download
    repo = "DeveloperOats/DBPedia_Classes"
    splits = {}
    for s, fn in (("train", "DBPEDIA_train.csv"), ("val", "DBPEDIA_val.csv"), ("test", "DBPEDIA_test.csv")):
        df = pd.read_csv(hf_hub_download(repo, fn, repo_type="dataset", cache_dir=os.path.join(raw_dir, "hf")))
        splits[s] = [{"text": t, "l1": a, "l2": b, "l3": c}
                     for t, a, b, c in zip(df["text"], df["l1"], df["l2"], df["l3"])]
    labels = {k: sorted({r[k] for s in splits.values() for r in s}) for k in ("l1", "l2", "l3")}
    hierarchy = sorted({(r["l1"], r["l2"], r["l3"]) for r in splits["train"]})
    save(root, "dbpedia", splits["train"], splits["val"], splits["test"],
         {"task": "single", "labels": labels, "hierarchy": hierarchy,
          "source": "https://huggingface.co/datasets/" + repo})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_root", default=LANGUAGE_DIR)
    p.add_argument("--nltk_dir", default=NLTK_DIR)
    p.add_argument("--raw_dir", default=RAW_DIR, help="download cache for DBpedia")
    p.add_argument("--datasets", nargs="+", default=["wordnet", "dbpedia"], choices=["wordnet", "dbpedia"])
    p.add_argument("--max_pos", type=int, default=100000,
                   help="positive pairs kept for wordnet_hypernym (0 = all ~743k)")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    os.makedirs(args.data_root, exist_ok=True)
    if "wordnet" in args.datasets:
        build_wordnet(args.data_root, args.nltk_dir, args.max_pos, args.seed)
    if "dbpedia" in args.datasets:
        build_dbpedia(args.data_root, args.raw_dir)

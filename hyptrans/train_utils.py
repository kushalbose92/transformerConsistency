"""Shared training utilities for the language / vision / graph Transformers."""
import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch

from hyptrans.layers import num_transformer_layers
from hyptrans.manifolds import build_manifold


# ----------------------------------------------------------------- arguments
def add_common_args(p: argparse.ArgumentParser):
    g = p.add_argument_group("model (shared by all modalities)")
    g.add_argument("--mode", choices=["euclidean", "hyperbolic"], required=True)
    g.add_argument("--n_heads", type=int, default=4)
    g.add_argument("--d_qkv", type=int, default=64, help="total dimension of Q, K, V (split over heads)")
    g.add_argument("--d_model", type=int, default=None, help="hidden size; default = d_qkv")
    g.add_argument("--d_ff", type=int, default=64, help="feed-forward hidden dimension")
    g.add_argument("--n_layers", type=int, default=None,
                   help="override; default l_n = 1 + floor(log2(n/128)/2), n = #training samples")
    g.add_argument("--dropout", type=float, default=None, help="default 0.1 (graph: 0.0)")
    g.add_argument("--attn_dropout", type=float, default=0.0)
    g.add_argument("--attn_score", choices=["dot", "dist"], default=None,
                   help="default: dot (euclidean), dist (hyperbolic)")
    g.add_argument("--norm_first", action="store_true", help="pre-LN instead of vanilla post-LN")
    g.add_argument("--activation", choices=["relu", "gelu"], default="relu")
    g.add_argument("--c", type=float, default=1.0, help="curvature magnitude (hyperbolic mode)")
    g.add_argument("--learn_c", action="store_true", help="learn the curvature (hyperbolic mode)")
    g.add_argument("--dist_scale_init", type=float, default=None,
                   help="initial temperature s of distance attention (score = -s * d); default sqrt(d_head)")
    g.add_argument("--no_head_norm", dest="head_norm", action="store_false",
                   help="drop the LayerNorm in front of the Euclidean head")
    g.add_argument("--ln_radius", type=float, default=1.0,
                   help="tangent-space norm after LayerNorm at init (hyperbolic mode)")

    g = p.add_argument_group("training")
    g.add_argument("--n_train", type=int, default=None,
                   help="sub-sample this many training samples (default: all); sets n for l_n")
    g.add_argument("--epochs", type=int, default=None)
    g.add_argument("--batch_size", type=int, default=None)
    g.add_argument("--lr", type=float, default=None)
    g.add_argument("--weight_decay", type=float, default=None)
    g.add_argument("--scheduler", choices=["cosine", "plateau", "none"], default=None)
    g.add_argument("--warmup_epochs", type=float, default=None)
    g.add_argument("--lr_patience", type=int, default=None, help="plateau scheduler patience")
    g.add_argument("--lr_factor", type=float, default=0.5)
    g.add_argument("--min_lr", type=float, default=1e-6, help="plateau: stop when lr < min_lr")
    g.add_argument("--clip", type=float, default=1.0, help="grad-norm clipping (0 = off)")
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--split_seed", type=int, default=0, help="seed for val split / n_train subsampling")
    g.add_argument("--num_workers", type=int, default=4)
    g.add_argument("--device", default=None)
    g.add_argument("--max_hours", type=float, default=22.0,
                   help="stop training after this wall time (keep below the Slurm --time limit)")
    g.add_argument("--out_dir", default="results")
    g.add_argument("--tag", default="", help="extra tag in the results file name")
    g.add_argument("--max_batches", type=int, default=None, help="debug: limit batches per epoch")
    g.add_argument("--eval_every", type=int, default=1)
    g.add_argument("--min_steps", type=int, default=0,
                   help="train at least this many optimizer steps: for small n the number of epochs is raised "
                        "(evaluation is then spaced out so that the number of evaluations stays ~ --epochs)")
    g.add_argument("--max_val", type=int, default=None,
                   help="use a fixed random subset of at most this many validation samples (model selection)")

    g = p.add_argument_group("checkpoints / inference")
    g.add_argument("--no_save_model", dest="save_model", action="store_false",
                   help="do not write best.pt / last.pt")
    g.add_argument("--resume", action="store_true",
                   help="continue from <out_dir>/<modality>/<dataset>/<run_name>/last.pt if it exists")
    g.add_argument("--ckpt", default=None,
                   help="inference: evaluate this best.pt on val/test (architecture args are taken from it)")
    return p


# arguments that describe the machine / I/O, not the model: never copied from a checkpoint
_RUNTIME_ARGS = {"device", "num_workers", "data_root", "cache_dir", "out_dir", "ckpt", "resume",
                 "max_batches", "batch_size", "download", "save_model", "max_hours", "eval_only"}


def apply_ckpt_args(args):
    """For --ckpt: restore the model/data arguments stored in the checkpoint so that exactly the
    trained architecture (and the same n_train subset, vocabulary, PE, ...) is rebuilt.
    Call right after parse_args(), before fill_defaults()."""
    args.eval_only = args.ckpt is not None
    if not args.eval_only:
        return args
    saved = torch.load(args.ckpt, map_location="cpu", weights_only=False)["args"]
    for k, v in saved.items():
        if k not in _RUNTIME_ARGS:
            setattr(args, k, v)
    return args


def fill_defaults(args, defaults):
    """Replace None-valued args by the dataset-specific defaults."""
    for k, v in defaults.items():
        if getattr(args, k, None) is None:
            setattr(args, k, v)
    if args.dropout is None:
        args.dropout = 0.1
    if args.d_model is None:
        args.d_model = args.d_qkv
    if args.dist_scale_init is None:
        args.dist_scale_init = math.sqrt(args.d_qkv // args.n_heads)
    if args.attn_score is None:
        args.attn_score = "dist" if args.mode == "hyperbolic" else "dot"
    return args


# --------------------------------------------------------------------- misc
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(name=None):
    if name:
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def subsample_indices(n_total, n_keep, seed):
    if n_keep is None or n_keep >= n_total:
        return list(range(n_total))
    g = torch.Generator().manual_seed(seed)
    return sorted(torch.randperm(n_total, generator=g)[:n_keep].tolist())


def resolve_depth(args, n_train):
    args.n_train_effective = n_train
    args.n_layers_formula = num_transformer_layers(n_train)
    if args.n_layers is None:
        args.n_layers = args.n_layers_formula
    return args.n_layers


def init_input_linear(weight, d_out=None):
    """Stem init (both modes): for unit-variance inputs the tangent-space embedding has norm ~1,
    so exp0 does not saturate at the boundary of the ball in hyperbolic mode.
    Works for Linear (d_out, fan_in) and Conv (d_out, C, k, k) weights."""
    d_out = weight.shape[0]
    fan_in = weight.numel() // d_out
    std = 1.0 / math.sqrt(fan_in * d_out)
    torch.nn.init.trunc_normal_(weight, std=std, a=-2 * std, b=2 * std)


def init_embedding(weight):
    """Embedding tables / learned positions: per-vector norm ~1 at init (both modes)."""
    torch.nn.init.normal_(weight, std=1.0 / math.sqrt(weight.shape[-1]))


def make_manifold(args):
    return build_manifold(args.mode, args.c, args.learn_c)


def encoder_kwargs(args):
    return dict(n_layers=args.n_layers, d_model=args.d_model, n_heads=args.n_heads, d_qkv=args.d_qkv,
                d_ff=args.d_ff, dropout=args.dropout, attn_dropout=args.attn_dropout, score=args.attn_score,
                norm_first=args.norm_first, activation=args.activation, ln_radius=args.ln_radius,
                dist_scale_init=args.dist_scale_init)


def setting_name(args):
    """'euclidean' or 'hyperbolic_c<c>' (+ '_learnc')."""
    if args.mode == "euclidean":
        return "euclidean"
    return "hyperbolic_c{:g}".format(args.c) + ("_learnc" if args.learn_c else "")


def val_subset(n_val, args):
    """Indices of the validation subset used for model selection (all if --max_val is not set)."""
    return subsample_indices(n_val, args.max_val, args.split_seed + 1)


def run_name(args):
    name = "{}_{}_L{}_n{}_seed{}".format(args.dataset, setting_name(args), args.n_layers,
                                         args.n_train_effective, args.seed)
    return name + ("_" + args.tag if args.tag else "")


# ------------------------------------------------------------------ fitting
def _warmup_cosine(optimizer, warmup_steps, total_steps):
    def f(step):
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, f)


def prob_rmse(logits, y):
    """RMSE between predicted class probabilities and one-hot labels: sqrt(mean_i sum_c (p_ic - y_ic)^2),
    i.e. the square root of the multi-class Brier score (0 = perfect, sqrt(2) = confidently wrong)."""
    p = torch.softmax(logits.float(), -1)
    p[torch.arange(len(y), device=y.device), y] -= 1.0
    return float(p.pow(2).sum(-1).mean().sqrt())


def ckpt_dir(args, modality):
    return os.path.join(args.out_dir, modality, args.dataset, run_name(args))


def _atomic_save(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _rng_state():
    return {"torch": torch.get_rng_state(), "numpy": np.random.get_state(), "python": random.getstate(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def _set_rng_state(st):
    torch.set_rng_state(st["torch"].cpu())
    np.random.set_state(st["numpy"])
    random.setstate(st["python"])
    if st.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([t.cpu() for t in st["cuda"]])


def evaluate_checkpoint(model, val_loader, test_loader, evaluate, args, logger=print):
    """Inference: load --ckpt into `model` and evaluate it on val and test."""
    ck = torch.load(args.ckpt, map_location=next(model.parameters()).device, weights_only=False)
    model.load_state_dict(ck["model"])
    t0 = time.time()
    val, test = evaluate(model, val_loader), evaluate(model, test_loader)
    metric = ck["metric"]
    logger("loaded {} (trained epoch {}) | val {} | test {}".format(args.ckpt, ck["epoch"], val, test))
    best = {"epoch": ck["epoch"], "val": val[metric], "test": test[metric], "val_all": val, "test_all": test}
    return best, [], time.time() - t0


def fit(model, train_loader, val_loader, test_loader, train_step, evaluate, args,
        metric="acc", higher_is_better=True, logger=print, modality="run"):
    """
    Generic loop.
      train_step(model, batch) -> (loss tensor, batch size)
      evaluate(model, loader)  -> dict with at least {'loss', metric}
    Model selection: best validation `metric`; the test score at that epoch is reported.
    Checkpoints (unless --no_save_model) in <out_dir>/<modality>/<dataset>/<run_name>/:
      best.pt  weights at the best validation epoch (+ args)  -> --ckpt best.pt for inference
      last.pt  full training state after every epoch          -> --resume continues from it
    With --ckpt the model is only evaluated (inference).
    """
    if getattr(args, "eval_only", False):
        return evaluate_checkpoint(model, val_loader, test_loader, evaluate, args, logger)
    device = next(model.parameters()).device
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = len(train_loader) if args.max_batches is None else min(len(train_loader), args.max_batches)
    if args.min_steps and args.epochs * steps_per_epoch < args.min_steps:
        base_epochs = args.epochs
        args.epochs = math.ceil(args.min_steps / steps_per_epoch)
        args.eval_every = max(args.eval_every, math.ceil(args.epochs / base_epochs))
        logger("min_steps {}: epochs {} -> {}, evaluating every {} epochs".format(
            args.min_steps, base_epochs, args.epochs, args.eval_every))
    if args.scheduler == "cosine":
        sched = _warmup_cosine(opt, int(args.warmup_epochs * steps_per_epoch), args.epochs * steps_per_epoch)
    elif args.scheduler == "plateau":
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, mode="min", factor=args.lr_factor, patience=args.lr_patience)
    else:
        sched = None

    better = (lambda a, b: a > b) if higher_is_better else (lambda a, b: a < b)
    best = {"epoch": -1, "val": None, "test": None}
    history = []
    start_epoch, elapsed0 = 1, 0.0
    cdir = ckpt_dir(args, modality)
    best_path, last_path = os.path.join(cdir, "best.pt"), os.path.join(cdir, "last.pt")
    if args.save_model:
        os.makedirs(cdir, exist_ok=True)
    if args.resume and os.path.isfile(last_path):
        ck = torch.load(last_path, map_location=device, weights_only=False)
        best, history, elapsed0 = ck["best"], ck["history"], ck["elapsed"]
        if ck.get("finished"):
            logger("resume: {} already finished, nothing to do".format(cdir))
            return best, history, elapsed0
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        if sched is not None:
            sched.load_state_dict(ck["sched"])
        _set_rng_state(ck["rng"])
        start_epoch = ck["epoch"] + 1
        logger("resume: continuing at epoch {} ({:.2f} h already done)".format(start_epoch, elapsed0 / 3600))
    t0 = time.time() - elapsed0
    stopped_early = False
    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        te = time.time()
        tot_loss, tot_n = 0.0, 0
        for i, batch in enumerate(train_loader):
            if args.max_batches is not None and i >= args.max_batches:
                break
            loss, bs = train_step(model, batch)
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite training loss at epoch {} batch {}".format(epoch, i))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if args.clip and args.clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            opt.step()
            if args.scheduler == "cosine":
                sched.step()
            tot_loss += loss.item() * bs
            tot_n += bs
        train_loss = tot_loss / max(1, tot_n)

        rec = {"epoch": epoch, "train_loss": train_loss, "lr": opt.param_groups[0]["lr"],
               "epoch_time": time.time() - te}
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            val = evaluate(model, val_loader)
            rec.update({"val_" + k: v for k, v in val.items()})
            if best["val"] is None or better(val[metric], best["val"]):
                # the test set is only evaluated when validation improves (= the reported epoch)
                test = evaluate(model, test_loader)
                rec.update({"test_" + k: v for k, v in test.items()})
                best = {"epoch": epoch, "val": val[metric], "test": test[metric],
                        "val_all": val, "test_all": test}
                if args.save_model:
                    _atomic_save({"model": model.state_dict(), "args": vars(args), "epoch": epoch,
                                  "metric": metric, "val": val, "test": test}, best_path)
            if args.scheduler == "plateau":
                sched.step(val["loss"])
            curv = ""
            if getattr(model, "manifold", None) is not None and model.manifold.is_hyperbolic:
                curv = " c={:.3f}".format(model.manifold.c.item())
            logger("ep {:4d} | lr {:.2e} | train loss {:.4f} | val loss {:.4f} {} {:.4f} | "
                   "best@{} test {} {:.4f} rmse {:.4f} | {:.1f}s{}".format(
                       epoch, rec["lr"], train_loss, val["loss"], metric, val[metric], best["epoch"], metric,
                       best["test"], best["test_all"].get("rmse", float("nan")), rec["epoch_time"], curv))
        history.append(rec)

        if args.scheduler == "plateau" and opt.param_groups[0]["lr"] < args.min_lr:
            logger("lr < min_lr: stopping")
            break
        if args.save_model:
            _atomic_save({"model": model.state_dict(), "opt": opt.state_dict(),
                          "sched": sched.state_dict() if sched is not None else None, "epoch": epoch,
                          "best": best, "history": history, "elapsed": time.time() - t0,
                          "rng": _rng_state()}, last_path)
        if (time.time() - t0) / 3600.0 > args.max_hours:
            logger("max_hours reached: stopping (rerun with --resume to continue)")
            stopped_early = True
            break
    total = time.time() - t0
    if args.save_model and not stopped_early:
        # training complete: keep only a small marker so that --resume does not retrain
        _atomic_save({"finished": True, "best": best, "history": history, "elapsed": total}, last_path)
    return best, history, total


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if torch.is_tensor(o):
        return o.tolist()
    return str(o)


def save_results(args, modality, best, history, total_time, n_params, extra=None):
    out_dir = os.path.join(args.out_dir, modality, args.dataset)
    os.makedirs(out_dir, exist_ok=True)
    extra = dict(extra or {}, setting=setting_name(args), n_train=args.n_train_effective)
    suffix = "_eval" if getattr(args, "eval_only", False) else ""
    path = os.path.join(out_dir, run_name(args) + suffix + ".json")
    res = {"modality": modality, "args": vars(args), "n_params": n_params, "best": best,
           "total_time_s": total_time, "history": history, "command": " ".join(sys.argv)}
    if extra:
        res.update(extra)
    with open(path, "w") as f:
        json.dump(res, f, indent=1, default=_json_default)
    return path


def describe_run(args, n_params, logger=print):
    logger("=" * 80)
    logger("mode={} dataset={} | n_train={} -> l_n formula={} | n_layers used={}".format(
        args.mode, args.dataset, args.n_train_effective, args.n_layers_formula, args.n_layers))
    logger("heads={} d_qkv={} d_model={} d_ff={} score={} norm_first={} | params={:,}".format(
        args.n_heads, args.d_qkv, args.d_model, args.d_ff, args.attn_score, args.norm_first, n_params))
    logger("epochs={} bs={} lr={} wd={} sched={} | device={}".format(
        args.epochs, args.batch_size, args.lr, args.weight_decay, args.scheduler, args.device))
    logger("=" * 80)

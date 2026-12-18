"""
Manifolds used by the Transformer layers.

Both classes expose the SAME interface, so one Transformer implementation
(hyptrans/layers.py) runs in Euclidean or hyperbolic mode just by swapping the
manifold object. Each Euclidean operation has a hyperbolic counterpart:

    Euclidean                      Poincare ball  (curvature -c)
    -----------------------------  ------------------------------------------------
    x + y                          Mobius addition          x (+)_c y
    W x + b                        Mobius mat-vec + bias    (W (x)_c x) (+)_c exp0(b)
    q . k / sqrt(d)  or -|q - k|   -d_c(q, k)               (geodesic distance score)
    sum_j a_ij v_j                 weighted gyromidpoint    (Einstein midpoint)
    concat(heads)                  beta-concatenation       (Shimizu et al., HNN++)
    relu(x)                        exp0(relu(log0(x)))
    LayerNorm / dropout            applied in the tangent space at the origin
    mean pooling                   gyromidpoint with uniform weights

Inputs enter the manifold with expmap0 and leave it with logmap0 (identity maps
in the Euclidean case), so losses are always computed in Euclidean space.

Poincare-ball formulas follow Ganea et al. (2018) "Hyperbolic Neural Networks"
and Shimizu et al. (2021) "Hyperbolic Neural Networks++"; mobius_add / matvec /
expmap0 / logmap0 are adapted from the HGCN-style manifolds/poincare.py used in
../design_choices_GT.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

MIN_NORM = 1e-15


def artanh(x, eps=1e-6):
    x = x.clamp(-1.0 + eps, 1.0 - eps)
    return 0.5 * (torch.log1p(x) - torch.log1p(-x))


def _norm(x, keepdim=True):
    return x.norm(dim=-1, p=2, keepdim=keepdim).clamp_min(MIN_NORM)


def _lbeta(a, b):
    return math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)


class Euclidean(nn.Module):
    """Flat space; every operation reduces to the vanilla Transformer one."""

    name = "euclidean"
    is_hyperbolic = False

    # --- maps between tangent space at origin and the manifold (identity) ---
    def expmap0(self, u):
        return u

    def logmap0(self, x):
        return x

    def proj(self, x):
        return x

    # --- arithmetic ---
    def add(self, x, y):
        return x + y

    def linear(self, x, weight, bias=None, groups=None):
        """x @ W^T + b.  With groups=G the output is reshaped to (..., G, d_out/G)."""
        out = F.linear(x, weight, bias)
        return out if groups is None else out.unflatten(-1, (groups, -1))

    def activation(self, x, fn):
        return fn(x)

    def tangent_op(self, x, fn):
        """Apply a Euclidean op (LayerNorm, dropout, ...) to x."""
        return fn(x)

    # --- attention primitives ---
    def dist_matrix(self, x, y):
        """Pairwise distances |x_i - y_j|:  (..., N, d), (..., M, d) -> (..., N, M)."""
        d2 = (x.pow(2).sum(-1, keepdim=True) + y.pow(2).sum(-1).unsqueeze(-2)
              - 2.0 * x @ y.transpose(-1, -2))
        return d2.clamp_min(1e-12).sqrt()

    def aggregate(self, weights, v):
        """sum_j w_ij v_j : (..., N, M) x (..., M, d) -> (..., N, d)."""
        return weights @ v

    def concat(self, xh):
        """(..., H, dh) -> (..., H*dh)."""
        return xh.flatten(-2)

    def pool(self, x, mask):
        """Masked mean over dim -2: x (B, N, d), mask (B, N) bool -> (B, d)."""
        w = mask.float()
        w = w / w.sum(-1, keepdim=True).clamp_min(1.0)
        return self.aggregate(w.unsqueeze(-2), x).squeeze(-2)

    def extra_repr(self):
        return "euclidean"


class PoincareBall(Euclidean):
    """Poincare ball  { x : c |x|^2 < 1 },  curvature -c (c fixed or learnable)."""

    name = "hyperbolic"
    is_hyperbolic = True

    def __init__(self, c=1.0, learnable=False):
        super().__init__()
        raw = torch.tensor(math.log(math.expm1(c)))  # softplus^{-1}(c)
        if learnable:
            self.raw_c = nn.Parameter(raw)
        else:
            self.register_buffer("raw_c", raw)
        self.learnable = learnable
        self.eps = {torch.float32: 4e-3, torch.float64: 1e-5}

    @property
    def c(self):
        return F.softplus(self.raw_c)

    def extra_repr(self):
        return "c={:.4f}, learnable={}".format(self.c.item(), self.learnable)

    # ------------------------------------------------------------------ basics
    def _clip(self, x, maxnorm):
        norm = _norm(x)
        return torch.where(norm > maxnorm, x / norm * maxnorm, x)

    def proj(self, x):
        return self._clip(x, (1.0 - self.eps[x.dtype]) / self.c.sqrt())

    def expmap0(self, u):
        sqrt_c = self.c.sqrt()
        u_norm = _norm(u)
        return self.proj(torch.tanh(sqrt_c * u_norm) * u / (sqrt_c * u_norm))

    def logmap0(self, x):
        sqrt_c = self.c.sqrt()
        x_norm = _norm(x)
        return artanh(sqrt_c * x_norm) * x / (sqrt_c * x_norm)

    def mobius_add(self, x, y):
        c = self.c
        x2 = x.pow(2).sum(-1, keepdim=True)
        y2 = y.pow(2).sum(-1, keepdim=True)
        xy = (x * y).sum(-1, keepdim=True)
        num = (1 + 2 * c * xy + c * y2) * x + (1 - c * x2) * y
        den = 1 + 2 * c * xy + c ** 2 * x2 * y2
        return num / den.clamp_min(MIN_NORM)

    def mobius_scalar(self, r, x):
        sqrt_c = self.c.sqrt()
        x_norm = _norm(x)
        return torch.tanh(r * artanh(sqrt_c * x_norm)) * x / (sqrt_c * x_norm)

    # -------------------------------------------------------------- arithmetic
    def add(self, x, y):
        return self.proj(self.mobius_add(x, y))

    def linear(self, x, weight, bias=None, groups=None):
        """
        Mobius mat-vec  W (x)_c x = tanh(|Wx|/|x| artanh(sqrt(c)|x|)) Wx / (sqrt(c)|Wx|)
        followed by Mobius addition of the bias exp0(b).
        With groups=G the output is split into G sub-balls (one per attention head):
        each block W_g (x)_c x is a Mobius mat-vec into its own ball B^{d_out/G}.
        """
        sqrt_c = self.c.sqrt()
        G = 1 if groups is None else groups
        x_norm = _norm(x).unsqueeze(-2)                            # (..., 1, 1)
        mx = F.linear(x, weight).unflatten(-1, (G, -1))           # (..., G, dg)
        mx_norm = _norm(mx)                                       # (..., G, 1)
        res = torch.tanh(mx_norm / x_norm * artanh(sqrt_c * x_norm)) * mx / (mx_norm * sqrt_c)
        res = self.proj(res)
        if bias is not None:
            hyp_bias = self.expmap0(bias.view(G, -1))
            res = self.add(res, hyp_bias)
        return res.squeeze(-2) if groups is None else res

    def activation(self, x, fn):
        return self.expmap0(fn(self.logmap0(x)))

    def tangent_op(self, x, fn):
        return self.expmap0(fn(self.logmap0(x)))

    # ------------------------------------------------------ attention primitives
    def dist_matrix(self, x, y):
        """
        Pairwise geodesic distance
          d_c(x, y) = 2/sqrt(c) artanh( sqrt( c|x-y|^2 / ((1-c|x|^2)(1-c|y|^2) + c|x-y|^2) ) )
        (equivalent to the arcosh form) computed with matmuls: O(N*M) memory, like dot-product attention.
        """
        c = self.c
        x2 = x.pow(2).sum(-1, keepdim=True)                       # (..., N, 1)
        y2 = y.pow(2).sum(-1).unsqueeze(-2)                       # (..., 1, M)
        d2 = (x2 + y2 - 2.0 * x @ y.transpose(-1, -2)).clamp_min(0.0)
        denom = (1 - c * x2).clamp_min(MIN_NORM) * (1 - c * y2).clamp_min(MIN_NORM)
        t = (c * d2 / (denom + c * d2)).clamp_min(1e-12).sqrt()
        return 2.0 / c.sqrt() * artanh(t)

    def aggregate(self, weights, v):
        """
        Weighted gyromidpoint (HNN++, eq. for the Poincare ball):
          m_i = 1/2 (x)_c [ sum_j w_ij lambda_j v_j / sum_j w_ij (lambda_j - 1) ],
          lambda_j = 2 / (1 - c|v_j|^2).
        Inner bracket = Einstein midpoint in Klein coordinates; 1/2 (x)_c maps it back.
        Invariant to the scale of w, so dropout on attention weights is safe.
        """
        c = self.c
        lam = 2.0 / (1 - c * v.pow(2).sum(-1, keepdim=True)).clamp_min(MIN_NORM)   # (..., M, 1)
        num = weights @ (lam * v)
        den = weights @ (lam - 1.0)
        klein = num / den.clamp_min(1e-10)
        klein = self._clip(klein, (1.0 - 1e-6) / c.sqrt())
        return self.proj(self.mobius_scalar(0.5, klein))

    def concat(self, xh):
        """beta-concatenation (HNN++): rescale tangent vectors so the result keeps the
        expected norm of a point in the bigger ball, then concatenate and map back."""
        H, dh = xh.shape[-2], xh.shape[-1]
        n = H * dh
        coef = math.exp(_lbeta(n / 2.0, 0.5) - _lbeta(dh / 2.0, 0.5))
        return self.expmap0((self.logmap0(xh) * coef).flatten(-2))


def build_manifold(mode, c=1.0, learn_c=False):
    if mode == "euclidean":
        return Euclidean()
    if mode == "hyperbolic":
        return PoincareBall(c=c, learnable=learn_c)
    raise ValueError("unknown mode '{}' (use euclidean | hyperbolic)".format(mode))

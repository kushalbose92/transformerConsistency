"""
Vanilla Transformer encoder written ONCE against the manifold interface in
hyptrans/manifolds.py.  With `Euclidean()` it is exactly the standard
(Vaswani et al.) encoder; with `PoincareBall()` every internal operation
(linear maps, residual additions, attention scores, value aggregation, head
concatenation, activations) is its hyperbolic counterpart.

Euclidean and hyperbolic models built with the same arguments therefore have
the same architecture and (up to the optional learnable curvature / attention
temperatures) the same parameter count.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def num_transformer_layers(n, n0=128):
    """l_n = 1 + floor( log2(n / n0) / 2 ),  clipped below at 1."""
    if n <= 0:
        raise ValueError("number of training samples must be positive")
    return max(1, 1 + int(math.floor(math.log2(n / float(n0)) / 2.0)))


class ManifoldLinear(nn.Module):
    """y = W x + b (Euclidean)  or  (W (x)_c x) (+)_c exp0(b) (hyperbolic)."""

    def __init__(self, manifold, d_in, d_out, bias=True, groups=None):
        super().__init__()
        self.manifold = manifold
        self.groups = groups
        self.weight = nn.Parameter(torch.empty(d_out, d_in))
        self.bias = nn.Parameter(torch.zeros(d_out)) if bias else None
        nn.init.xavier_uniform_(self.weight)

    def forward(self, x):
        return self.manifold.linear(x, self.weight, self.bias, groups=self.groups)

    def extra_repr(self):
        return "d_in={}, d_out={}, groups={}".format(self.weight.shape[1], self.weight.shape[0], self.groups)


class ManifoldLayerNorm(nn.Module):
    """LayerNorm (applied in the tangent space at the origin in hyperbolic mode).

    In hyperbolic mode the gain is initialised to radius/sqrt(d) so that the
    normalised tangent vector has norm ~radius; with the default gain of 1 its
    norm would be sqrt(d) (=8 for d=64) and exp0 would push every point onto the
    boundary of the ball (tanh saturation, vanishing gradients).
    """

    def __init__(self, manifold, d, radius=1.0):
        super().__init__()
        self.manifold = manifold
        self.ln = nn.LayerNorm(d)
        if manifold.is_hyperbolic:
            nn.init.constant_(self.ln.weight, radius / math.sqrt(d))

    def forward(self, x):
        return self.manifold.tangent_op(x, self.ln)


class ManifoldDropout(nn.Module):
    def __init__(self, manifold, p):
        super().__init__()
        self.manifold = manifold
        self.p = p

    def forward(self, x):
        if not self.training or self.p == 0.0:
            return x
        return self.manifold.tangent_op(x, lambda t: F.dropout(t, self.p, True))


class ManifoldMultiHeadAttention(nn.Module):
    """
    Multi-head self-attention.

    score = 'dot' : <log0 q, log0 k> / sqrt(dh)          (vanilla scaled dot product)
    score = 'dist': -exp(s_h) * d(q, k)                     (geodesic / Euclidean distance,
                                                             learnable per-head temperature)
    Values are aggregated with manifold.aggregate (weighted sum / gyromidpoint).
    attn_mask : bool, broadcastable to (B, H, N, N); True = may attend.
    attn_bias : float, broadcastable to (B, H, N, N), added to the scores (e.g. edge-type bias).
    """

    def __init__(self, manifold, d_model, n_heads, d_qkv=None, dropout=0.0, score="dot", dist_scale_init=1.0):
        super().__init__()
        d_qkv = d_model if d_qkv is None else d_qkv
        assert d_qkv % n_heads == 0, "d_qkv must be divisible by n_heads"
        assert score in ("dot", "dist")
        self.manifold = manifold
        self.n_heads = n_heads
        self.d_head = d_qkv // n_heads
        self.score = score
        self.q_proj = ManifoldLinear(manifold, d_model, d_qkv, groups=n_heads)
        self.k_proj = ManifoldLinear(manifold, d_model, d_qkv, groups=n_heads)
        self.v_proj = ManifoldLinear(manifold, d_model, d_qkv, groups=n_heads)
        self.o_proj = ManifoldLinear(manifold, d_qkv, d_model)
        self.attn_drop = nn.Dropout(dropout)
        if score == "dist":
            self.log_scale = nn.Parameter(torch.full((n_heads,), math.log(dist_scale_init)))

    def forward(self, x, attn_mask=None, attn_bias=None, return_attn=False):
        m = self.manifold
        # (B, N, H, dh) -> (B, H, N, dh); for hyperbolic each head lives in its own ball
        q = self.q_proj(x).transpose(-3, -2)
        k = self.k_proj(x).transpose(-3, -2)
        v = self.v_proj(x).transpose(-3, -2)

        if self.score == "dot":
            scores = m.logmap0(q) @ m.logmap0(k).transpose(-1, -2) / math.sqrt(self.d_head)
        else:
            scores = -self.log_scale.exp().view(-1, 1, 1) * m.dist_matrix(q, k)
        if attn_bias is not None:
            scores = scores + attn_bias
        if attn_mask is not None:
            scores = scores.masked_fill(~attn_mask, float("-inf"))
        attn = torch.softmax(scores, dim=-1)
        attn = self.attn_drop(attn)

        out = m.aggregate(attn, v)                    # (B, H, N, dh)
        out = m.concat(out.transpose(-3, -2))         # (B, N, H*dh)
        out = self.o_proj(out)
        return (out, attn) if return_attn else out


class ManifoldFeedForward(nn.Module):
    """W2 act(W1 x + b1) + b2 with Mobius mat-vecs / tangent activation in hyperbolic mode."""

    def __init__(self, manifold, d_model, d_ff, dropout=0.0, activation="relu"):
        super().__init__()
        self.manifold = manifold
        self.fc1 = ManifoldLinear(manifold, d_model, d_ff)
        self.fc2 = ManifoldLinear(manifold, d_ff, d_model)
        self.act = {"relu": F.relu, "gelu": F.gelu}[activation]
        self.drop = ManifoldDropout(manifold, dropout)

    def forward(self, x):
        h = self.manifold.activation(self.fc1(x), self.act)
        return self.fc2(self.drop(h))


class ManifoldTransformerLayer(nn.Module):
    """
    Post-LN (vanilla) :  h = LN(x (+) Drop(MHA(x)));  out = LN(h (+) Drop(FFN(h)))
    Pre-LN            :  h = x (+) Drop(MHA(LN(x)));  out = h (+) Drop(FFN(LN(h)))
    where (+) is + (Euclidean) or Mobius addition (hyperbolic).
    """

    def __init__(self, manifold, d_model, n_heads, d_qkv, d_ff, dropout=0.1, attn_dropout=0.0,
                 score="dot", norm_first=False, activation="relu", ln_radius=1.0, dist_scale_init=1.0):
        super().__init__()
        self.manifold = manifold
        self.norm_first = norm_first
        self.attn = ManifoldMultiHeadAttention(manifold, d_model, n_heads, d_qkv, attn_dropout, score,
                                               dist_scale_init)
        self.ffn = ManifoldFeedForward(manifold, d_model, d_ff, dropout, activation)
        self.ln1 = ManifoldLayerNorm(manifold, d_model, ln_radius)
        self.ln2 = ManifoldLayerNorm(manifold, d_model, ln_radius)
        self.drop1 = ManifoldDropout(manifold, dropout)
        self.drop2 = ManifoldDropout(manifold, dropout)

    def forward(self, x, attn_mask=None, attn_bias=None):
        m = self.manifold
        if self.norm_first:
            x = m.add(x, self.drop1(self.attn(self.ln1(x), attn_mask, attn_bias)))
            x = m.add(x, self.drop2(self.ffn(self.ln2(x))))
        else:
            x = self.ln1(m.add(x, self.drop1(self.attn(x, attn_mask, attn_bias))))
            x = self.ln2(m.add(x, self.drop2(self.ffn(x))))
        return x


class ManifoldTransformerEncoder(nn.Module):
    def __init__(self, manifold, n_layers, d_model, n_heads, d_qkv, d_ff, dropout=0.1,
                 attn_dropout=0.0, score="dot", norm_first=False, activation="relu", ln_radius=1.0,
                 dist_scale_init=1.0):
        super().__init__()
        self.manifold = manifold
        self.layers = nn.ModuleList([
            ManifoldTransformerLayer(manifold, d_model, n_heads, d_qkv, d_ff, dropout, attn_dropout,
                                     score, norm_first, activation, ln_radius, dist_scale_init)
            for _ in range(n_layers)
        ])
        self.final_ln = ManifoldLayerNorm(manifold, d_model, ln_radius) if norm_first else None

    def forward(self, x, attn_mask=None, attn_bias=None):
        for layer in self.layers:
            x = layer(x, attn_mask, attn_bias)
        if self.final_ln is not None:
            x = self.final_ln(x)
        return x


class EuclideanHead(nn.Module):
    """Euclidean side of the model: optional LayerNorm on log0(h), then the head.
    The LayerNorm (used identically in both modes) puts the head input on the same scale
    whatever the radius of the hidden states in the ball (tangent norm ~ln_radius in
    hyperbolic mode vs ~sqrt(d) in Euclidean mode)."""

    def __init__(self, d, head, norm=True):
        super().__init__()
        self.norm = nn.LayerNorm(d) if norm else nn.Identity()
        self.head = head

    def forward(self, x):
        return self.head(self.norm(x))


class MLPReadout(nn.Module):
    """Euclidean MLP head (as in Dwivedi & Bresson's Graph Transformer): d -> d/2 -> d/4 -> out."""

    def __init__(self, d_in, d_out, L=2):
        super().__init__()
        dims = [d_in // 2 ** l for l in range(L + 1)]
        self.layers = nn.ModuleList([nn.Linear(dims[l], dims[l + 1]) for l in range(L)])
        self.out = nn.Linear(dims[L], d_out)

    def forward(self, x):
        for lin in self.layers:
            x = F.relu(lin(x))
        return self.out(x)

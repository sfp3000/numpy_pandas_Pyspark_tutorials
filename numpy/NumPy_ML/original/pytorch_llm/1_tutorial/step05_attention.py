"""
===============================================================================
 STEP 5 of 8:  CAUSAL SELF-ATTENTION  (written out by hand, in PyTorch)
===============================================================================

THE IDEA (same as the NumPy course)
    Every token makes three vectors from its own vector:
        query  q : "what am I looking for?"
        key    k : "what do I contain?"
        value  v : "what do I hand over if chosen?"
    Token i scores every earlier token j with q_i . k_j / sqrt(D), turns the
    scores into shares with softmax, and takes the weighted average of the
    values. "Causal" means token i may only look at tokens 0..i, so the model
    cannot peek at the word it is supposed to predict.

        allowed (x) for T = 4:      j=0 1 2 3
                               i=0   x . . .
                               i=1   x x . .
                               i=2   x x x .
                               i=3   x x x x

    Multi-head: C is split into H heads of size D = C / H that attend
    independently; a final Linear ("proj") mixes them back together.

WHAT IS DIFFERENT IN PYTORCH
    * No backward(). Autograd differentiates the forward pass for us.
    * We write every step out by hand so you can see it. PyTorch also has a
      one-line, much faster version, F.scaled_dot_product_attention, which
      does steps 4-7 below in one fused operation (on newer GPUs this is the
      "FlashAttention" algorithm). The demo checks that both give the same
      result. The compact folder uses the fast version.
    * Dropout on the attention weights and on the output (see step 4).

KV CACHE (for generating text, see step 8)
    When generating one token at a time, the keys and values of earlier
    tokens never change. We store them in a dict and only compute q, k, v for
    the newest token. The new queries are then the LAST T of S positions, and
    the mask below accounts for that.

HOW TO RUN THE DEMO
    python step05_attention.py
    Next: step06_model.py
===============================================================================
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model, n_head, dropout=0.0):
        super().__init__()
        assert d_model % n_head == 0, "d_model must split evenly into heads"
        self.n_head = n_head
        self.qkv = nn.Linear(d_model, 3 * d_model)    # q, k and v for all heads at once
        self.proj = nn.Linear(d_model, d_model)       # mixes the heads' outputs
        self.attn_drop = nn.Dropout(dropout)          # drops some attention weights
        self.resid_drop = nn.Dropout(dropout)         # drops some output numbers

    def forward(self, x, kv=None):
        B, T, C = x.shape
        H = self.n_head
        D = C // H

        # 1. q, k, v for every token: (B, T, 3C) -> three tensors of (B, T, C)
        q, k, v = self.qkv(x).split(C, dim=-1)

        # 2. Split into heads: (B, T, C) -> (B, T, H, D) -> (B, H, T, D)
        #    .view() is PyTorch's name for a reshape that never copies data.
        q = q.view(B, T, H, D).transpose(1, 2)
        k = k.view(B, T, H, D).transpose(1, 2)
        v = v.view(B, T, H, D).transpose(1, 2)

        # 3. KV cache (generation only): prepend the stored keys and values.
        if kv is not None:
            if "k" in kv:
                k = torch.cat([kv["k"], k], dim=2)
                v = torch.cat([kv["v"], v], dim=2)
            kv["k"], kv["v"] = k, v
        S = k.size(2)       # number of keys (S = T during training)

        # 4. Scores: every query against every key. (B,H,T,D) @ (B,H,D,S) -> (B,H,T,S)
        scores = q @ k.transpose(-2, -1) / math.sqrt(D)

        # 5. Causal mask. Query i is at overall position S - T + i, so it may
        #    see keys 0 .. S-T+i. tril(diagonal=S-T) builds exactly that
        #    True/False pattern; masked_fill puts -inf where it is False.
        allowed = torch.ones(T, S, dtype=torch.bool, device=x.device).tril(diagonal=S - T)
        scores = scores.masked_fill(~allowed, float("-inf"))

        # 6. Softmax over the keys gives weights that add up to 1 in each row.
        weights = F.softmax(scores, dim=-1)
        weights = self.attn_drop(weights)
        self.last_weights = weights.detach()     # kept only so the demo can print it

        # 7. Weighted average of the values: (B,H,T,S) @ (B,H,S,D) -> (B,H,T,D)
        out = weights @ v

        # 8. Glue the heads back together and mix them.
        #    .contiguous() is needed because transpose only changes how the
        #    data is read, and view() needs it laid out in order.
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_drop(self.proj(out))


# --------------------------------------------------------------------- demo
if __name__ == "__main__":
    torch.manual_seed(0)
    B, T, C, H = 1, 5, 8, 2
    attn = CausalSelfAttention(C, H).eval()
    with torch.no_grad():
        attn.qkv.weight.mul_(3)        # bigger weights make the pattern easier to see

    x = torch.randn(B, T, C)
    with torch.no_grad():               # no training here, so skip recording for autograd
        y = attn(x)
    torch.set_printoptions(precision=2, sci_mode=False)
    print(f"input {tuple(x.shape)} -> output {tuple(y.shape)}\n")
    print("Attention weights of head 0 (row = token, column = token it looks at):")
    print(attn.last_weights[0, 0])

    # The same computation with PyTorch's fused function.
    with torch.no_grad():
        q, k, v = (t.view(B, T, H, C // H).transpose(1, 2) for t in attn.qkv(x).split(C, -1))
        fast = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        fast = attn.proj(fast.transpose(1, 2).reshape(B, T, C))
    print(f"\nHand-written attention == F.scaled_dot_product_attention: {torch.allclose(y, fast, atol=1e-6)}")

    # The KV cache gives the same answer, one token at a time.
    cache = {}
    with torch.no_grad():
        pieces = [attn(x[:, :3], kv=cache)] + [attn(x[:, i:i + 1], kv=cache) for i in (3, 4)]
    print(f"KV cache, token by token, matches the full pass: {torch.allclose(torch.cat(pieces, 1), y, atol=1e-6)}")

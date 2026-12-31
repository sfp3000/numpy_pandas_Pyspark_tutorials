"""
===============================================================================
 STEP 6 of 8:  ASSEMBLE THE GPT
===============================================================================

THE WHOLE MODEL ON ONE PAGE (identical in design to the NumPy course)

    token ids (B, T)
        |  token embedding + position embedding, then dropout
        v
    x (B, T, C)
        |  repeat n_layer times:  ---------------- one transformer Block -----
        |     x = x + Attention(LayerNorm(x))     tokens share information
        |     x = x + MLP(LayerNorm(x))           each token thinks on its own
        |  -------------------------------------------------------------------
        v
    LayerNorm -> Linear "head" that shares its weights with the token embedding
        v
    logits (B, T, V): a score for every possible next token, at every position

THE THREE IDEAS (see the NumPy course, step 6, for the longer story)
    * Residual connections, "x = x + f(x)": blocks add corrections to a
      running stream, and gradients flow straight back through the "+".
    * Pre-norm: LayerNorm before attention and before the MLP.
    * Weight tying: self.head.weight = self.wte.weight. In PyTorch this one
      line makes both layers use the very same tensor; autograd adds up the
      gradient from both uses automatically (in NumPy we did that by hand).

THE LOSS LIVES IN forward()
    If you pass targets, forward() also returns the cross-entropy loss. That
    keeps the training loop short: logits, loss = model(x, y).

SIZE: BIGGER THAN THE NUMPY MODEL, BECAUSE A GPU CAN AFFORD IT
                    NumPy version    this version
    context         128 tokens       256 tokens
    layers          4                6
    heads           4                6
    width (C)       256              384
    parameters      4.2 million      12.3 million  (about 47 MB as float32)

    Where the 12.3 million live:
      token embedding   4096 x 384                    1,572,864
      position embed.    256 x 384                       98,304
      each block (attention 591,360 + MLP 1,181,568
                  + two LayerNorms 1,536)              1,774,464
      6 blocks                                        10,646,784
      final LayerNorm                                       768
      output head: shared with the token embedding, so 0 extra
      TOTAL                                           12,318,720

HOW TO RUN THE DEMO
    python step06_model.py
    Next: step07_train.py
===============================================================================
"""
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from step05_attention import CausalSelfAttention


@dataclass
class GPTConfig:
    """All the numbers that decide the model's size, in one place."""
    vocab_size: int = 4096   # V: how many different tokens exist
    block_size: int = 256    # the longest sequence the model can read at once ("context")
    n_layer: int = 6         # how many Blocks are stacked
    n_head: int = 6          # attention heads per Block
    d_model: int = 384       # C: length of every token vector
    dropout: float = 0.1     # fraction of numbers zeroed during training


class MLP(nn.Module):
    """Linear C -> 4C, GELU, Linear 4C -> C, applied to each token separately."""

    def __init__(self, cfg):
        super().__init__()
        self.fc = nn.Linear(cfg.d_model, 4 * cfg.d_model)
        self.proj = nn.Linear(4 * cfg.d_model, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        # approximate="tanh" is the GPT-2 formula we used in NumPy.
        return self.drop(self.proj(F.gelu(self.fc(x), approximate="tanh")))


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg.d_model, cfg.n_head, cfg.dropout)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.mlp = MLP(cfg)

    def forward(self, x, kv=None):
        x = x + self.attn(self.ln1(x), kv)
        x = x + self.mlp(self.ln2(x))
        return x


class GPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.d_model)    # token embedding
        self.wpe = nn.Embedding(cfg.block_size, cfg.d_model)    # position embedding
        self.drop = nn.Dropout(cfg.dropout)
        # nn.ModuleList, not a plain list: otherwise PyTorch would not see the
        # blocks' parameters (and the optimizer would never train them).
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.head.weight = self.wte.weight                       # weight tying

        # Initialization, as in GPT-2: small random weights (std 0.02), zero
        # biases. PyTorch's own defaults would also train, but this matches
        # the NumPy version. self.apply() calls _init_weights on every module.
        self.apply(self._init_weights)
        # Layers that ADD into the residual stream start even smaller, so the
        # stream does not grow with depth (two such writes per block).
        for name, p in self.named_parameters():
            if name.endswith("proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)

    def num_params(self):
        # .parameters() lists the tied weight only once.
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx, targets=None, kv=None, pos0=0):
        """idx: (B, T) token ids. Returns (logits (B, T, V), loss or None).

        kv and pos0 are for generation only: kv holds one cache dict per
        block, pos0 is the position of the first token in idx.
        """
        B, T = idx.shape
        assert pos0 + T <= self.cfg.block_size, "sequence is longer than block_size"

        positions = torch.arange(pos0, pos0 + T, device=idx.device)
        x = self.wte(idx) + self.wpe(positions)       # (B,T,C) + (T,C): broadcasting
        x = self.drop(x)

        for i, block in enumerate(self.blocks):
            x = block(x, None if kv is None else kv[i])

        logits = self.head(self.ln_f(x))              # (B, T, V)

        loss = None
        if targets is not None:
            # cross_entropy wants (N, V) scores and (N,) targets, so flatten B and T.
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss


# --------------------------------------------------------------------- demo
if __name__ == "__main__":
    torch.manual_seed(0)
    model = GPT(GPTConfig())
    print("Parameters, part by part:")
    for name, p in model.named_parameters():
        if name.startswith(("wte", "wpe", "ln_f", "blocks.0.")):
            print(f"  {name:<26} {str(tuple(p.shape)):<14} {p.numel():>10,}")
    print("  (blocks 1-5 look the same as block 0; head.weight IS wte.weight, so it is not listed)")
    print(f"TOTAL {model.num_params():,} parameters = {model.num_params() * 4 / 2**20:.1f} MB as float32\n")

    x = torch.randint(0, 4096, (2, 16))
    y = torch.randint(0, 4096, (2, 16))
    logits, loss = model(x, y)
    print(f"logits {tuple(logits.shape)}, loss of the untrained model {loss.item():.3f} "
          f"(random guessing gives log(4096) = {math.log(4096):.3f})")
    loss.backward()     # autograd fills p.grad for all 12 million parameters
    print(f"after loss.backward(): wte.weight.grad has shape {tuple(model.wte.weight.grad.shape)}")

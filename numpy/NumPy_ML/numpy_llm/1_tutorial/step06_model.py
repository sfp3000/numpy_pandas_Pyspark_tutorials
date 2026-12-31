"""
===============================================================================
 STEP 6 of 10:  ASSEMBLE THE GPT
===============================================================================

THE WHOLE MODEL ON ONE PAGE

    token ids (B, T)
        |
        |  token embedding (what each token is)
        |  + position embedding (where it is: attention itself ignores order)
        v
    x (B, T, C)
        |
        |  repeat n_layer times:  ---------------- one transformer Block -----
        |     x = x + Attention(LayerNorm(x))     tokens share information
        |     x = x + MLP(LayerNorm(x))           each token thinks on its own
        |  -------------------------------------------------------------------
        v
    LayerNorm
        |
        |  multiply by the token embedding table again (transposed)
        v
    logits (B, T, V): a score for every possible next token, at every position

THREE IDEAS TO NOTICE
    1. RESIDUAL CONNECTIONS:  "x = x + f(x)" instead of "x = f(x)".
       Each block only ADDS a correction to x. This "residual stream" lets the
       gradient flow straight from the loss back to the first layer, which is
       what makes deep networks trainable. In backward, the gradient simply
       splits: one copy goes through f, one copy skips around it.

    2. PRE-NORM:  LayerNorm is applied before attention and before the MLP,
       not after. This is what GPT-2 and later models do; it trains more
       stably.

    3. WEIGHT TYING:  the output layer reuses the token embedding table.
       If the vector for "cat" is close to the model's final vector, then
       "cat" gets a high score. It saves V x C parameters (1 million here).

MLP (multi-layer perceptron, also called the feed-forward network)
    Linear C -> 4C, GELU, Linear 4C -> C. It works on each token separately.
    Most of a transformer's parameters live here.

PARAMETER COUNT FOR THE DEFAULT SIZE (V=4096, block 128, C=256, 4 layers)
    token embedding    4096 x 256             1,048,576
    position embedding  128 x 256                32,768
    one block:  2 LayerNorms                      1,024
                attention qkv + proj            263,168
                MLP fc + proj                   525,568
                total per block                 789,760
    4 blocks                                  3,159,040
    final LayerNorm                                 512
    TOTAL                                     4,240,896  (about 4.2 million)
    Stored as float32 (4 bytes each): about 16 MB.

HOW TO RUN THE DEMO
    python step06_model.py
    Next: step07_gradcheck.py
===============================================================================
"""
import json
import math
from dataclasses import asdict, dataclass

import numpy as np

from step04_layers import GELU, Embedding, Layer, LayerNorm, Linear, cross_entropy
from step05_attention import CausalSelfAttention


class MLP(Layer):
    def __init__(self, d_model, rng, proj_std=0.02):
        super().__init__()
        self.fc = Linear(d_model, 4 * d_model, rng)
        self.act = GELU()
        self.proj = Linear(4 * d_model, d_model, rng, proj_std)

    def forward(self, x):
        return self.proj.forward(self.act.forward(self.fc.forward(x)))

    def backward(self, dy):
        # Reverse order of forward.
        return self.fc.backward(self.act.backward(self.proj.backward(dy)))


class Block(Layer):
    def __init__(self, d_model, n_head, rng, proj_std=0.02):
        super().__init__()
        self.ln1 = LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_head, rng, proj_std)
        self.ln2 = LayerNorm(d_model)
        self.mlp = MLP(d_model, rng, proj_std)

    def forward(self, x, kv=None):
        x = x + self.attn.forward(self.ln1.forward(x), kv)
        x = x + self.mlp.forward(self.ln2.forward(x))
        return x

    def backward(self, dy):
        # Second line of forward:  out = x + mlp(ln2(x))
        #   gradient to x = dy (the skip path) + the path through ln2 and mlp
        dy = dy + self.ln2.backward(self.mlp.backward(dy))
        # First line of forward:   x = x + attn(ln1(x)), same pattern.
        dy = dy + self.ln1.backward(self.attn.backward(dy))
        return dy


@dataclass
class GPTConfig:
    """All the numbers that decide the model's size, in one place."""
    vocab_size: int = 4096   # V: how many different tokens exist
    block_size: int = 128    # the longest sequence the model can read at once ("context")
    n_layer: int = 4         # how many Blocks are stacked
    n_head: int = 4          # attention heads per Block
    d_model: int = 256       # C: length of every token vector


class GPT(Layer):
    def __init__(self, cfg, seed=0):
        super().__init__()
        rng = np.random.default_rng(seed)
        self.cfg = cfg

        # Each block ADDS its output to the residual stream, so with many blocks
        # the stream would keep growing. GPT-2 shrinks the starting weights of
        # the layers that write into the stream by 1/sqrt(2 * n_layer)
        # (two writes per block: attention and MLP).
        proj_std = 0.02 / math.sqrt(2 * cfg.n_layer)

        self.wte = Embedding(cfg.vocab_size, cfg.d_model, rng)   # "word token embedding"
        self.wpe = Embedding(cfg.block_size, cfg.d_model, rng)   # "word position embedding"
        self.blocks = [Block(cfg.d_model, cfg.n_head, rng, proj_std) for _ in range(cfg.n_layer)]
        self.ln_f = LayerNorm(cfg.d_model)                       # final LayerNorm
        self.zero_grad()

    def forward(self, idx, kv=None, pos0=0):
        """idx: (B, T) token ids  ->  logits: (B, T, V).

        kv and pos0 are only for generation with a KV cache: kv holds one cache
        dict per block, pos0 is the position of the first token in idx.
        """
        B, T = idx.shape
        assert pos0 + T <= self.cfg.block_size, "sequence is longer than block_size"

        tok = self.wte.forward(idx)                          # (B, T, C)
        pos = self.wpe.forward(np.arange(pos0, pos0 + T))    # (T, C), same for every batch row
        x = tok + pos                                        # broadcasting adds pos to each row

        for i, block in enumerate(self.blocks):
            x = block.forward(x, None if kv is None else kv[i])

        self.x_final = self.ln_f.forward(x)                  # cache for backward
        W = self.wte.params["W"]                             # (V, C), the tied table
        return self.x_final @ W.T                            # (B, T, V)

    def backward(self, dlogits):
        """dlogits: (B, T, V) from cross_entropy. Fills every parameter's gradient."""
        W = self.wte.params["W"]
        V, C = W.shape

        # Output layer: logits = x_final @ W^T. Gradient for the TIED table,
        # first contribution (the second comes from the input side, below).
        self.wte.grads["W"] += dlogits.reshape(-1, V).T @ self.x_final.reshape(-1, C)
        dx = dlogits @ W                                     # (B, T, C)

        dx = self.ln_f.backward(dx)
        for block in reversed(self.blocks):                  # last block first
            dx = block.backward(dx)

        # x = tok + pos: the gradient goes to both unchanged. pos was shared by
        # every batch row, so its gradient is the sum over the batch.
        self.wpe.backward(dx.sum(axis=0))
        self.wte.backward(dx)                                # second contribution (+=)


# =============================================================================
#  Checkpoints: save and load everything needed to continue later
# =============================================================================
def save_checkpoint(path, model, opt=None, step=0):
    """One .npz file (a zip of NumPy arrays) with the settings, the weights,
    and optionally the optimizer's memory, so training can resume exactly."""
    arrays = {f"param.{name}": layer.params[key] for name, layer, key in model.named_parameters()}
    if opt is not None:
        arrays.update(opt.state_dict())
    # Write to a temporary file first, then rename: if the computer crashes
    # while saving, the previous checkpoint is still intact.
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, config=json.dumps(asdict(model.cfg)), step=step, **arrays)
    tmp.replace(path)


def load_checkpoint(path):
    """Return (model, step, state). Give `state` to the optimizer to resume training."""
    with np.load(path) as f:
        state = dict(f)
    cfg = GPTConfig(**json.loads(str(state["config"])))
    model = GPT(cfg)
    for name, layer, key in model.named_parameters():
        layer.params[key][...] = state[f"param.{name}"]
    return model, int(state["step"]), state


# --------------------------------------------------------------------- demo
if __name__ == "__main__":
    model = GPT(GPTConfig())
    print("Parameters, part by part:")
    for name, layer, key in model.named_parameters():
        if name.startswith(("wte", "wpe", "ln_f", "blocks.0.")):
            print(f"  {name:<24} {str(layer.params[key].shape):<14} {layer.params[key].size:>10,}")
    print("  (blocks 1-3 look the same as block 0)")
    print(f"TOTAL {model.num_params():,} parameters = {model.num_params() * 4 / 2**20:.1f} MB as float32\n")

    rng = np.random.default_rng(1)
    x = rng.integers(0, 4096, (2, 16))
    y = rng.integers(0, 4096, (2, 16))
    logits = model.forward(x)
    loss, dlogits = cross_entropy(logits, y)
    print(f"logits {logits.shape}, loss of the untrained model {loss:.3f} "
          f"(random guessing would give log(4096) = {math.log(4096):.3f})")
    model.backward(dlogits)
    print("backward pass done; every parameter now has a gradient of the same shape.")

"""A small GPT (decoder-only transformer) and checkpoint save/load."""
import json
from dataclasses import asdict, dataclass

import numpy as np

from layers import Block, Embedding, Layer, LayerNorm


@dataclass
class GPTConfig:
    vocab_size: int = 4096
    block_size: int = 128
    n_layer: int = 4
    n_head: int = 4
    d_model: int = 256


class GPT(Layer):
    def __init__(self, cfg, seed=0):
        super().__init__()
        rng = np.random.default_rng(seed)
        self.cfg = cfg
        proj_std = 0.02 / (2 * cfg.n_layer) ** 0.5  # keeps the residual stream's size steady with depth
        self.wte = Embedding(cfg.vocab_size, cfg.d_model, rng)
        self.wpe = Embedding(cfg.block_size, cfg.d_model, rng)
        self.blocks = [Block(cfg.d_model, cfg.n_head, rng, proj_std) for _ in range(cfg.n_layer)]
        self.ln_f = LayerNorm(cfg.d_model)
        self.zero_grad()

    def forward(self, idx, kv=None, pos0=0):
        """idx (B, T) token ids -> logits (B, T, vocab). The output layer reuses wte (weight tying)."""
        T = idx.shape[1]
        assert pos0 + T <= self.cfg.block_size, "sequence longer than block_size"
        x = self.wte.forward(idx) + self.wpe.forward(np.arange(pos0, pos0 + T))
        for i, block in enumerate(self.blocks):
            x = block.forward(x, None if kv is None else kv[i])
        self.xf = self.ln_f.forward(x)
        return self.xf @ self.wte.params["W"].T

    def backward(self, dlogits):
        W = self.wte.params["W"]
        self.wte.grads["W"] += dlogits.reshape(-1, W.shape[0]).T @ self.xf.reshape(-1, W.shape[1])
        dx = self.ln_f.backward(dlogits @ W)
        for block in reversed(self.blocks):
            dx = block.backward(dx)
        self.wpe.backward(dx.sum(0))
        self.wte.backward(dx)


def save_checkpoint(path, model, opt=None, step=0):
    arrays = {f"param.{n}": layer.params[k] for n, layer, k in model.named_parameters()}
    if opt is not None:
        arrays.update(opt.state_dict())
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, config=json.dumps(asdict(model.cfg)), step=step, **arrays)
    tmp.replace(path)


def load_checkpoint(path):
    """Return (model, step, state); pass `state` to AdamW.load_state_dict to resume training."""
    with np.load(path) as f:
        state = dict(f)
    model = GPT(GPTConfig(**json.loads(str(state["config"]))))
    for n, layer, k in model.named_parameters():
        layer.params[k][...] = state[f"param.{n}"]
    return model, int(state["step"]), state

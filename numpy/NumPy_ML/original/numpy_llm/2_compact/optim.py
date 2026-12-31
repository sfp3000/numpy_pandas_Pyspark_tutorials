"""AdamW, gradient clipping and the learning-rate schedule."""
import math

import numpy as np


class AdamW:
    """Adam with decoupled weight decay. Decay applies to matrices only, not biases or norm gains."""

    def __init__(self, model, lr=1e-3, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1):
        self.model, self.lr, (self.b1, self.b2), self.eps, self.wd = model, lr, betas, eps, weight_decay
        self.t = 0
        self.m = {n: np.zeros_like(layer.params[k]) for n, layer, k in model.named_parameters()}
        self.v = {n: np.zeros_like(m) for n, m in self.m.items()}

    def step(self, lr=None):
        lr = self.lr if lr is None else lr
        self.t += 1
        c1, c2 = 1 - self.b1**self.t, 1 - self.b2**self.t
        for n, layer, k in self.model.named_parameters():
            p, g, m, v = layer.params[k], layer.grads[k], self.m[n], self.v[n]
            m += (1 - self.b1) * (g - m)
            v += (1 - self.b2) * (g * g - v)
            if p.ndim == 2:
                p *= 1 - lr * self.wd
            p -= lr * (m / c1) / (np.sqrt(v / c2) + self.eps)

    def state_dict(self):
        return {"adam.t": self.t, **{f"adam.m.{n}": a for n, a in self.m.items()},
                **{f"adam.v.{n}": a for n, a in self.v.items()}}

    def load_state_dict(self, state):
        self.t = int(state["adam.t"])
        for n in self.m:
            self.m[n][...] = state[f"adam.m.{n}"]
            self.v[n][...] = state[f"adam.v.{n}"]


def clip_grad_norm(model, max_norm):
    """Scale all gradients together so their combined norm is at most max_norm. Returns the norm before."""
    grads = [layer.grads[k] for _, layer, k in model.named_parameters()]
    norm = math.sqrt(sum(float((g * g).sum()) for g in grads))
    if norm > max_norm:
        for g in grads:
            g *= max_norm / norm
    return norm


def lr_at(step, max_lr, min_lr, warmup, total):
    """Linear warmup, then cosine decay from max_lr down to min_lr."""
    if step < warmup:
        return max_lr * (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return min_lr + 0.5 * (max_lr - min_lr) * (1 + math.cos(math.pi * progress))

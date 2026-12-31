"""Transformer building blocks with hand-written forward and backward passes."""
import math

import numpy as np

GELU_K = math.sqrt(2 / math.pi)


def _init(rng, shape, std):
    return (rng.standard_normal(shape) * std).astype(np.float32)


class Layer:
    """A layer owns `params` and matching `grads`. backward(dy) adds into grads and returns dx."""

    def __init__(self):
        self.params, self.grads = {}, {}

    def children(self):
        for name, v in vars(self).items():
            if isinstance(v, Layer):
                yield name, v
            elif isinstance(v, list):
                yield from ((f"{name}.{i}", x) for i, x in enumerate(v) if isinstance(x, Layer))

    def named_parameters(self, prefix=""):
        """Yield (name, layer, key) for every parameter in this layer and its children."""
        for k in self.params:
            yield prefix + k, self, k
        for name, child in self.children():
            yield from child.named_parameters(f"{prefix}{name}.")

    def zero_grad(self):
        for _, layer, k in self.named_parameters():
            layer.grads[k] = np.zeros_like(layer.params[k])

    def astype(self, dtype):
        for _, layer, k in self.named_parameters():
            layer.params[k] = layer.params[k].astype(dtype)
        self.zero_grad()
        return self

    def num_params(self):
        return sum(layer.params[k].size for _, layer, k in self.named_parameters())


class Linear(Layer):
    def __init__(self, n_in, n_out, rng, std=0.02):
        super().__init__()
        self.params = {"W": _init(rng, (n_in, n_out), std), "b": np.zeros(n_out, np.float32)}

    def forward(self, x):
        self.x = x
        return x @ self.params["W"] + self.params["b"]

    def backward(self, dy):
        x2, dy2 = self.x.reshape(-1, self.x.shape[-1]), dy.reshape(-1, dy.shape[-1])
        self.grads["W"] += x2.T @ dy2
        self.grads["b"] += dy2.sum(0)
        return dy @ self.params["W"].T


class Embedding(Layer):
    def __init__(self, n, d, rng, std=0.02):
        super().__init__()
        self.params = {"W": _init(rng, (n, d), std)}

    def forward(self, idx):
        self.idx = idx
        return self.params["W"][idx]

    def backward(self, dy):
        np.add.at(self.grads["W"], self.idx.ravel(), dy.reshape(-1, dy.shape[-1]))


class LayerNorm(Layer):
    def __init__(self, d, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.params = {"g": np.ones(d, np.float32), "b": np.zeros(d, np.float32)}

    def forward(self, x):
        mu = x.mean(-1, keepdims=True)
        self.rstd = 1.0 / np.sqrt(x.var(-1, keepdims=True) + self.eps)
        self.xhat = (x - mu) * self.rstd
        return self.xhat * self.params["g"] + self.params["b"]

    def backward(self, dy):
        d = dy.shape[-1]
        self.grads["g"] += (dy * self.xhat).reshape(-1, d).sum(0)
        self.grads["b"] += dy.reshape(-1, d).sum(0)
        dxhat = dy * self.params["g"]
        return self.rstd * (dxhat - dxhat.mean(-1, keepdims=True)
                            - self.xhat * (dxhat * self.xhat).mean(-1, keepdims=True))


class GELU(Layer):
    """tanh approximation of GELU, as in GPT-2."""

    def forward(self, x):
        self.x = x
        self.t = np.tanh(GELU_K * (x + 0.044715 * x**3))
        return 0.5 * x * (1 + self.t)

    def backward(self, dy):
        x, t = self.x, self.t
        return dy * (0.5 * (1 + t) + 0.5 * x * (1 - t**2) * GELU_K * (1 + 3 * 0.044715 * x**2))


class CausalSelfAttention(Layer):
    def __init__(self, d, n_head, rng, proj_std=0.02):
        super().__init__()
        self.n_head = n_head
        self.qkv = Linear(d, 3 * d, rng)
        self.proj = Linear(d, d, rng, proj_std)

    def forward(self, x, kv=None):
        """kv: optional dict caching past keys/values (inference only)."""
        B, T, C = x.shape
        H, D = self.n_head, C // self.n_head
        q, k, v = (a.reshape(B, T, H, D).transpose(0, 2, 1, 3)
                   for a in np.split(self.qkv.forward(x), 3, axis=-1))
        if kv is not None:
            if "k" in kv:
                k, v = np.concatenate([kv["k"], k], 2), np.concatenate([kv["v"], v], 2)
            kv["k"], kv["v"] = k, v
        S = k.shape[2]
        att = q @ k.transpose(0, 1, 3, 2) * D**-0.5
        # Query i is the (S - T + i)-th position overall, so it may see keys 0..S-T+i.
        att = att + np.triu(np.full((T, S), -np.inf, att.dtype), S - T + 1)
        att = np.exp(att - att.max(-1, keepdims=True))
        att /= att.sum(-1, keepdims=True)
        self.q, self.k, self.v, self.att = q, k, v, att
        return self.proj.forward((att @ v).transpose(0, 2, 1, 3).reshape(B, T, C))

    def backward(self, dy):
        B, T, C = dy.shape
        H, D = self.n_head, C // self.n_head
        dy = self.proj.backward(dy).reshape(B, T, H, D).transpose(0, 2, 1, 3)
        q, k, v, att = self.q, self.k, self.v, self.att
        datt = dy @ v.transpose(0, 1, 3, 2)
        dv = att.transpose(0, 1, 3, 2) @ dy
        ds = att * (datt - (datt * att).sum(-1, keepdims=True)) * D**-0.5
        dq, dk = ds @ k, ds.transpose(0, 1, 3, 2) @ q
        merged = [a.transpose(0, 2, 1, 3).reshape(B, T, C) for a in (dq, dk, dv)]
        return self.qkv.backward(np.concatenate(merged, -1))


class MLP(Layer):
    def __init__(self, d, rng, proj_std=0.02):
        super().__init__()
        self.fc, self.act, self.proj = Linear(d, 4 * d, rng), GELU(), Linear(4 * d, d, rng, proj_std)

    def forward(self, x):
        return self.proj.forward(self.act.forward(self.fc.forward(x)))

    def backward(self, dy):
        return self.fc.backward(self.act.backward(self.proj.backward(dy)))


class Block(Layer):
    """Pre-norm transformer block: x + attn(ln1(x)), then x + mlp(ln2(x))."""

    def __init__(self, d, n_head, rng, proj_std=0.02):
        super().__init__()
        self.ln1, self.attn = LayerNorm(d), CausalSelfAttention(d, n_head, rng, proj_std)
        self.ln2, self.mlp = LayerNorm(d), MLP(d, rng, proj_std)

    def forward(self, x, kv=None):
        x = x + self.attn.forward(self.ln1.forward(x), kv)
        return x + self.mlp.forward(self.ln2.forward(x))

    def backward(self, dy):
        dy = dy + self.ln2.backward(self.mlp.backward(dy))
        return dy + self.ln1.backward(self.attn.backward(dy))


def cross_entropy(logits, targets):
    """Mean negative log-likelihood of `targets`, and its gradient with respect to `logits`."""
    flat = logits.reshape(-1, logits.shape[-1])
    z = flat - flat.max(-1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(-1, keepdims=True))
    rows, t = np.arange(len(flat)), targets.ravel()
    dlogits = np.exp(logp)
    dlogits[rows, t] -= 1
    return float(-logp[rows, t].mean()), (dlogits / len(flat)).reshape(logits.shape)

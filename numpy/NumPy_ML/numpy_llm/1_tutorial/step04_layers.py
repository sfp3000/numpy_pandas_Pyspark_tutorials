"""
===============================================================================
 STEP 4 of 10:  THE BASIC LAYERS, WITH FORWARD AND BACKWARD PASSES
===============================================================================

THE BIG PICTURE
    A neural network is a chain of simple functions ("layers"). Training means
    nudging the numbers inside the layers ("parameters" or "weights") so the
    final output gets a little better each step.

    To know which way to nudge each parameter we need its GRADIENT: how much
    the loss (the error score) goes up when that parameter goes up a tiny bit.
    Then we move each parameter a small step in the opposite direction.

FORWARD AND BACKWARD
    Every layer in this file has two methods:

      forward(x)   computes the output y from the input x, and REMEMBERS
                   whatever it will need later (we call that the "cache").

      backward(dy) receives dy = d(loss)/d(y), "how the loss depends on my
                   output", and returns dx = d(loss)/d(x), "how the loss
                   depends on my input". On the way it also computes the
                   gradients of its own parameters and ADDS them into
                   self.grads.

    This is the CHAIN RULE from calculus, applied one layer at a time:
        forward:   x -> [layer 1] -> [layer 2] -> [layer 3] -> loss
        backward:  dx <- [layer 1] <- [layer 2] <- [layer 3] <- 1
    Running the chain backwards like this is called "backpropagation".

    PyTorch does the backward part automatically. Here we write every one by
    hand, which is the whole point of building it in NumPy.

WHY "ADD INTO" GRADIENTS (+=) INSTEAD OF SETTING THEM (=)?
    Sometimes one parameter is used in two places. Our GPT uses the token
    embedding table at the input AND at the output ("weight tying"). Each use
    contributes part of the gradient, and the parts must be added together.
    So we zero all gradients before each step and always use +=.

SHAPES
    B = batch size (how many text windows at once)
    T = time / sequence length (tokens per window)
    C = channels (the width of each token's vector, called d_model)
    V = vocabulary size
    A token's "vector" is just a list of C numbers that describes it.

HOW TO RUN THE DEMO
    python step04_layers.py
    Next: step05_attention.py
===============================================================================
"""
import math

import numpy as np


def init_weights(rng, shape, std):
    """Small random numbers from a bell curve (normal distribution).

    Starting from small random values (not zeros) makes every unit start a
    little different, so they can learn different things. 0.02 is GPT-2's choice.
    float32 uses half the memory of NumPy's default float64 and is precise enough.
    """
    return (rng.standard_normal(shape) * std).astype(np.float32)


# =============================================================================
#  The base class: bookkeeping shared by every layer
# =============================================================================
class Layer:
    """Every layer has a `params` dict and a `grads` dict with the same keys.

    Layers can contain other layers (a transformer block contains attention,
    which contains two Linear layers...). The helpers below walk that tree so
    the optimizer can find every parameter, wherever it lives.
    """

    def __init__(self):
        self.params = {}
        self.grads = {}

    def children(self):
        """Yield (name, sub_layer) for layers stored as attributes or in lists."""
        for name, value in vars(self).items():
            if isinstance(value, Layer):
                yield name, value
            elif isinstance(value, list):
                for i, item in enumerate(value):
                    if isinstance(item, Layer):
                        yield f"{name}.{i}", item

    def named_parameters(self, prefix=""):
        """Yield (full_name, layer, key) for every parameter, e.g.
        ("blocks.0.attn.qkv.W", <Linear>, "W").  layer.params[key] is the array."""
        for key in self.params:
            yield prefix + key, self, key
        for name, child in self.children():
            yield from child.named_parameters(f"{prefix}{name}.")

    def zero_grad(self):
        """Set every gradient to zero, before a new backward pass."""
        for _, layer, key in self.named_parameters():
            layer.grads[key] = np.zeros_like(layer.params[key])

    def astype(self, dtype):
        """Convert all parameters to another number type (step 7 uses float64)."""
        for _, layer, key in self.named_parameters():
            layer.params[key] = layer.params[key].astype(dtype)
        self.zero_grad()
        return self

    def num_params(self):
        return sum(layer.params[key].size for _, layer, key in self.named_parameters())


# =============================================================================
#  Linear:  y = x @ W + b
# =============================================================================
class Linear(Layer):
    """The workhorse of every neural network: a matrix multiply plus a bias.

    Each output number is a weighted sum of all input numbers, plus a constant.
        x: (..., n_in)    W: (n_in, n_out)    b: (n_out,)    y: (..., n_out)
    The "..." means any leading shape, e.g. (B, T).
    """

    def __init__(self, n_in, n_out, rng, std=0.02):
        super().__init__()
        self.params = {"W": init_weights(rng, (n_in, n_out), std),
                       "b": np.zeros(n_out, np.float32)}

    def forward(self, x):
        self.x = x                                   # cache: needed for dW
        return x @ self.params["W"] + self.params["b"]

    def backward(self, dy):
        # Flatten (B, T, n) into (B*T, n): every token is one more example.
        x2 = self.x.reshape(-1, self.x.shape[-1])     # (N, n_in)
        dy2 = dy.reshape(-1, dy.shape[-1])            # (N, n_out)

        # y = xW + b, so:
        #   dL/dW = x^T @ dy   (each weight connects one input to one output)
        #   dL/db = sum of dy over all examples
        #   dL/dx = dy @ W^T   (send the error back along the same weights)
        self.grads["W"] += x2.T @ dy2                 # (n_in, n_out)
        self.grads["b"] += dy2.sum(axis=0)            # (n_out,)
        return dy @ self.params["W"].T                # (..., n_in)


# =============================================================================
#  Embedding: a lookup table
# =============================================================================
class Embedding(Layer):
    """Row i of the table is the vector for item i.

    Token embedding:    item = token id   (table V x C)
    Position embedding: item = position   (table block_size x C)

    Looking up a row is the same as multiplying a "one-hot" vector (all zeros
    except a 1 at position i) by the table, just much faster.
    """

    def __init__(self, n_items, dim, rng, std=0.02):
        super().__init__()
        self.params = {"W": init_weights(rng, (n_items, dim), std)}

    def forward(self, idx):
        self.idx = idx                     # cache: which rows were used
        return self.params["W"][idx]       # idx (B, T) -> (B, T, C)

    def backward(self, dy):
        # Only the rows we looked up receive gradient. If a token appeared
        # three times, its row gets three contributions added together.
        # np.add.at adds correctly even when the same row repeats (a plain
        # W[idx] += dy would silently keep only one of the repeats).
        np.add.at(self.grads["W"], self.idx.ravel(), dy.reshape(-1, dy.shape[-1]))
        # No dx: the input is whole numbers (ids), which have no gradient.


# =============================================================================
#  LayerNorm: keep every token's vector at a steady scale
# =============================================================================
class LayerNorm(Layer):
    """For each token vector separately:
        1. subtract its mean          -> centred on 0
        2. divide by its spread (std) -> spread of 1
        3. multiply by g and add b    -> learned scale and shift
    Without this, numbers can grow or shrink layer after layer and training
    becomes unstable.
    """

    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps    # tiny number that avoids dividing by zero
        self.params = {"g": np.ones(dim, np.float32), "b": np.zeros(dim, np.float32)}

    def forward(self, x):
        mean = x.mean(axis=-1, keepdims=True)                      # (B, T, 1)
        var = x.var(axis=-1, keepdims=True)                        # (B, T, 1)
        self.rstd = 1.0 / np.sqrt(var + self.eps)                  # "reciprocal std"
        self.xhat = (x - mean) * self.rstd                         # normalized x
        return self.xhat * self.params["g"] + self.params["b"]

    def backward(self, dy):
        C = dy.shape[-1]
        # The scale and shift are the easy part (like a Linear with a diagonal W).
        self.grads["g"] += (dy * self.xhat).reshape(-1, C).sum(axis=0)
        self.grads["b"] += dy.reshape(-1, C).sum(axis=0)

        # The normalization is the tricky part: every output depends on every
        # input through the mean and the variance. Working through the calculus
        # gives this compact formula (it is checked numerically in step 7):
        #     dx = rstd * (dxhat - mean(dxhat) - xhat * mean(dxhat * xhat))
        # In words: remove the part of the gradient that would only shift the
        # mean, and the part that would only change the spread, because
        # normalization undoes both anyway.
        dxhat = dy * self.params["g"]
        return self.rstd * (dxhat
                            - dxhat.mean(axis=-1, keepdims=True)
                            - self.xhat * (dxhat * self.xhat).mean(axis=-1, keepdims=True))


# =============================================================================
#  GELU: the non-linearity
# =============================================================================
GELU_K = math.sqrt(2 / math.pi)


class GELU(Layer):
    """A smooth version of ReLU (ReLU = "keep positives, zero the negatives").

    Without a non-linear function between them, two Linear layers collapse into
    one Linear layer, and the network could only learn straight-line rules.

    We use the tanh formula from GPT-2:
        gelu(x) = 0.5 * x * (1 + tanh(K * (x + 0.044715 * x^3))),  K = sqrt(2/pi)
    It has no parameters.
    """

    def forward(self, x):
        self.x = x
        self.t = np.tanh(GELU_K * (x + 0.044715 * x**3))     # cache tanh, reused below
        return 0.5 * x * (1 + self.t)

    def backward(self, dy):
        x, t = self.x, self.t
        # Product rule on 0.5 * x * (1 + t), with d(tanh u)/du = 1 - tanh(u)^2:
        inner_slope = GELU_K * (1 + 3 * 0.044715 * x**2)
        slope = 0.5 * (1 + t) + 0.5 * x * (1 - t**2) * inner_slope
        return dy * slope


# =============================================================================
#  Cross-entropy: the loss function
# =============================================================================
def cross_entropy(logits, targets):
    """How surprised is the model by the real next token?

    logits:  (B, T, V)  one raw score per vocabulary entry, per position
    targets: (B, T)     the id of the token that really came next

    1. softmax turns scores into probabilities:  p = exp(s) / sum(exp(s))
    2. the loss is -log(p[correct token]), averaged over all positions.
       If the model gives the right token probability 1, the loss is 0.
       Guessing uniformly among 4096 tokens gives log(4096) = 8.3.

    Returns (loss, dlogits). The gradient is famously simple:
        dlogits = p - onehot(target)
    i.e. push down every wrong score by its probability, and push up the
    correct one by (1 - its probability). We divide by N because the loss
    is an average over N positions.
    """
    V = logits.shape[-1]
    flat = logits.reshape(-1, V)                          # (N, V), N = B*T
    # Subtracting the row maximum does not change softmax, but prevents
    # exp() from overflowing on big scores ("numerically stable" softmax).
    z = flat - flat.max(axis=-1, keepdims=True)
    log_probs = z - np.log(np.exp(z).sum(axis=-1, keepdims=True))

    rows = np.arange(len(flat))
    t = targets.ravel()
    loss = -log_probs[rows, t].mean()

    dlogits = np.exp(log_probs)                           # probabilities p
    dlogits[rows, t] -= 1                                 # p - onehot
    dlogits /= len(flat)
    return float(loss), dlogits.reshape(logits.shape)


# --------------------------------------------------------------------- demo
if __name__ == "__main__":
    rng = np.random.default_rng(0)
    B, T, C, V = 2, 3, 8, 10

    ids = rng.integers(0, V, (B, T))
    emb, ln, fc, act = Embedding(V, C, rng), LayerNorm(C), Linear(C, V, rng), GELU()
    for layer in (emb, ln, fc, act):
        layer.zero_grad()

    x = emb.forward(ids)
    print("token ids        ", ids.shape, "->", "embedding", x.shape)
    h = ln.forward(x)
    print("after LayerNorm   mean of each vector ~0:", np.round(h.mean(-1), 6).ravel())
    print("                  std of each vector  ~1:", np.round(h.std(-1), 3).ravel())
    logits = act.forward(fc.forward(h))
    print("logits           ", logits.shape)

    loss, dlogits = cross_entropy(logits, rng.integers(0, V, (B, T)))
    print(f"loss {loss:.3f}   (a random guess among {V} tokens scores log({V}) = {math.log(V):.3f})")

    # Backward, in the reverse order of forward.
    emb.backward(ln.backward(fc.backward(act.backward(dlogits))))
    print("gradient shapes   W of Linear:", fc.grads["W"].shape, "  embedding table:", emb.grads["W"].shape)
    used = sorted(int(i) for i in set(ids.ravel()))
    print(f"rows of the embedding table that got gradient: {[i for i in range(V) if emb.grads['W'][i].any()]}"
          f"  (the ids used were {used})")

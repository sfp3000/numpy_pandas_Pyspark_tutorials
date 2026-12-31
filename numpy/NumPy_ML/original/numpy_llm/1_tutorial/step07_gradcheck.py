"""
===============================================================================
 STEP 7 of 10:  PROVE THAT EVERY BACKWARD PASS IS CORRECT  (gradient checking)
===============================================================================

WHY THIS MATTERS
    A wrong backward pass does NOT crash. The model still trains, just badly,
    and you will never know why. This is the most common bug when you write
    backpropagation by hand. So before training, we check every layer.

THE TRICK: MEASURE THE SLOPE DIRECTLY
    The gradient says "if I nudge this number up by a tiny h, the loss changes
    by gradient * h". We can test that literally:

        numerical gradient = (loss(w + h) - loss(w - h)) / (2h)

    This is slow (two full forward passes per number) but needs no calculus,
    so it is a trustworthy referee. If it agrees with our backward pass to
    many decimal places, the backward pass is right.

THREE DETAILS
    1. float64 ("double precision", about 16 digits) instead of float32
       (about 7 digits), so rounding errors do not hide real mistakes.
    2. Bigger random weights (0.5 instead of 0.02), so every path through the
       layer carries a real signal and a broken path cannot hide.
    3. For a single layer we invent a loss: loss = sum(output * r) with a
       random r. Then d(loss)/d(output) is exactly r, and we can feed r into
       backward() as dy.

WHAT "RELATIVE ERROR" MEANS HERE
    |numerical - analytic| divided by the largest gradient in that array.
    Correct code gives about 1e-9 or smaller; a real bug gives 1e-2 or worse.
    (We divide by the largest gradient, not by each entry's own size, because
    some true gradients are exactly zero. Example: adding the same number to
    every attention score of a row changes nothing after softmax, so the key
    bias has zero gradient.)

HOW TO RUN
    python step07_gradcheck.py
    Next: step08_optimizer.py
===============================================================================
"""
import numpy as np

from step04_layers import GELU, Embedding, LayerNorm, Linear, cross_entropy
from step05_attention import CausalSelfAttention
from step06_model import GPT, MLP, Block, GPTConfig

TOLERANCE = 1e-6


def randomize(layer, rng):
    """Switch to float64 and fill every parameter with N(0, 0.5^2) random values."""
    layer.astype(np.float64)
    for _, sub, key in layer.named_parameters():
        sub.params[key][...] = rng.standard_normal(sub.params[key].shape) * 0.5
    return layer


def compare(name, loss_fn, pairs, rng, samples=10, h=1e-5):
    """pairs: list of (array, its analytic gradient).
    For `samples` random entries of each array, measure the slope numerically."""
    worst = 0.0
    for array, grad in pairs:
        scale = max(float(np.abs(grad).max()), 1e-8)
        for _ in range(samples):
            i = tuple(int(rng.integers(n)) for n in array.shape)   # a random entry
            original = array[i]

            array[i] = original + h
            loss_up = loss_fn()
            array[i] = original - h
            loss_down = loss_fn()
            array[i] = original                                    # put it back!

            numerical = (loss_up - loss_down) / (2 * h)
            worst = max(worst, abs(numerical - grad[i]) / scale)

    verdict = "ok" if worst < TOLERANCE else "FAIL"
    print(f"{name:<22} worst relative error {worst:.1e}   {verdict}")
    return worst < TOLERANCE


def check_layer(name, layer, x, rng):
    randomize(layer, rng)
    r = rng.standard_normal(layer.forward(x).shape)

    def loss_fn():
        return float((layer.forward(x) * r).sum())

    # Analytic gradients: one forward, one backward with dy = r.
    layer.forward(x)
    dx = layer.backward(r)

    pairs = [(sub.params[key], sub.grads[key]) for _, sub, key in layer.named_parameters()]
    if dx is not None:            # Embedding has no input gradient
        pairs.append((x, dx))
    return compare(name, loss_fn, pairs, rng)


def check_whole_model(rng):
    """The real loss (cross-entropy) through a tiny GPT: tests everything together,
    including weight tying, the residual connections and the position embedding."""
    cfg = GPTConfig(vocab_size=13, block_size=6, n_layer=2, n_head=2, d_model=8)
    model = randomize(GPT(cfg), rng)
    x = rng.integers(0, 13, (2, 6))
    y = rng.integers(0, 13, (2, 6))

    def loss_fn():
        return cross_entropy(model.forward(x), y)[0]

    _, dlogits = cross_entropy(model.forward(x), y)
    model.backward(dlogits)
    pairs = [(sub.params[key], sub.grads[key]) for _, sub, key in model.named_parameters()]
    return compare("whole GPT + loss", loss_fn, pairs, rng)


def main():
    rng = np.random.default_rng(0)

    def random_input():
        return rng.standard_normal((2, 5, 8))       # B=2, T=5, C=8

    results = [
        check_layer("Linear", Linear(8, 6, rng), random_input(), rng),
        check_layer("Embedding", Embedding(10, 8, rng), rng.integers(0, 10, (2, 5)), rng),
        check_layer("LayerNorm", LayerNorm(8), random_input(), rng),
        check_layer("GELU", GELU(), random_input(), rng),
        check_layer("CausalSelfAttention", CausalSelfAttention(8, 2, rng), random_input(), rng),
        check_layer("MLP", MLP(8, rng), random_input(), rng),
        check_layer("Block", Block(8, 2, rng), random_input(), rng),
        check_whole_model(rng),
    ]
    print("\nAll gradients are correct." if all(results) else "\nSOME GRADIENTS ARE WRONG.")


if __name__ == "__main__":
    main()

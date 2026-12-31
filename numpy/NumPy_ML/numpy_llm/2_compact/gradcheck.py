"""Compare every hand-written backward pass with numerical derivatives (float64, tiny sizes)."""
import numpy as np

from layers import GELU, MLP, Block, CausalSelfAttention, Embedding, LayerNorm, Linear, cross_entropy
from model import GPT, GPTConfig

TOLERANCE = 1e-6


def randomize(layer, rng):
    """Use float64 and larger random weights than the 0.02 init, so every path carries real signal."""
    layer.astype(np.float64)
    for _, sub, k in layer.named_parameters():
        sub.params[k][...] = rng.standard_normal(sub.params[k].shape) * 0.5
    return layer


def check(name, loss_fn, pairs, rng, samples=10, h=1e-5):
    """pairs: (array, analytic_grad). Nudge random entries of each array and compare slopes.

    Errors are measured relative to the largest gradient in the array, because some true
    gradients are exactly zero (e.g. the key bias: softmax ignores a constant added to a row).
    """
    worst = 0.0
    for arr, grad in pairs:
        scale = max(float(np.abs(grad).max()), 1e-8)
        for _ in range(samples):
            i = tuple(int(rng.integers(s)) for s in arr.shape)
            old = arr[i]
            arr[i] = old + h
            up = loss_fn()
            arr[i] = old - h
            down = loss_fn()
            arr[i] = old
            num = (up - down) / (2 * h)
            worst = max(worst, abs(num - grad[i]) / scale)
    print(f"{name:<20} worst relative error {worst:.1e}  {'ok' if worst < TOLERANCE else 'FAIL'}")
    return worst < TOLERANCE


def check_layer(name, layer, x, rng):
    randomize(layer, rng)
    r = rng.standard_normal(layer.forward(x).shape)  # loss = sum(output * r), so d(loss)/d(output) = r
    layer.forward(x)
    dx = layer.backward(r)
    pairs = [(sub.params[k], sub.grads[k]) for _, sub, k in layer.named_parameters()]
    if dx is not None:
        pairs.append((x, dx))
    return check(name, lambda: float((layer.forward(x) * r).sum()), pairs, rng)


def check_model(rng):
    model = randomize(GPT(GPTConfig(vocab_size=13, block_size=6, n_layer=2, n_head=2, d_model=8)), rng)
    x, y = rng.integers(0, 13, (2, 6)), rng.integers(0, 13, (2, 6))
    model.backward(cross_entropy(model.forward(x), y)[1])
    pairs = [(sub.params[k], sub.grads[k]) for _, sub, k in model.named_parameters()]
    return check("GPT + cross-entropy", lambda: cross_entropy(model.forward(x), y)[0], pairs, rng)


def main():
    rng = np.random.default_rng(0)
    x = lambda: rng.standard_normal((2, 5, 8))
    results = [
        check_layer("Linear", Linear(8, 6, rng), x(), rng),
        check_layer("Embedding", Embedding(10, 8, rng), rng.integers(0, 10, (2, 5)), rng),
        check_layer("LayerNorm", LayerNorm(8), x(), rng),
        check_layer("GELU", GELU(), x(), rng),
        check_layer("Attention", CausalSelfAttention(8, 2, rng), x(), rng),
        check_layer("MLP", MLP(8, rng), x(), rng),
        check_layer("Block", Block(8, 2, rng), x(), rng),
        check_model(rng),
    ]
    print("all gradients correct" if all(results) else "SOME GRADIENTS ARE WRONG")


if __name__ == "__main__":
    main()

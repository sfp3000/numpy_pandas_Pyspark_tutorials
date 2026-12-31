"""
===============================================================================
 STEP 8 of 10:  THE OPTIMIZER  (how the weights actually change)
===============================================================================

PLAIN GRADIENT DESCENT
    w = w - lr * gradient
    "lr" (learning rate) is the step size. Too big: the loss jumps around or
    explodes. Too small: training takes forever.

ADAM: GRADIENT DESCENT WITH MEMORY
    Plain gradient descent struggles because gradients are noisy (each batch
    is a small random sample) and some weights get huge gradients while
    others get tiny ones. Adam keeps two running averages for every weight:

      m = average of recent gradients          ("momentum": the steady direction)
      v = average of recent squared gradients  (how big the gradients usually are)

    and steps by  lr * m / sqrt(v).  Dividing by sqrt(v) gives every weight a
    step of about the same size, whatever the scale of its gradient.

    "Bias correction": m and v start at 0, so for the first steps they are too
    small. Dividing by (1 - beta^t) fixes that; it fades to 1 after a few
    hundred steps.

ADAMW = ADAM + WEIGHT DECAY
    Every step we also shrink the weights a little:  w = w * (1 - lr * wd).
    This keeps weights from growing without reason and helps the model
    generalize. We only decay the weight matrices, not biases or LayerNorm
    gains: those are few, and shrinking them toward 0 would just hurt.

GRADIENT CLIPPING
    Once in a while a batch produces a gigantic gradient, and one step would
    wreck the weights. We measure the length of ALL gradients together (the
    "norm" = square root of the sum of all squares) and, if it is above a
    limit (1.0), scale everything down so it equals the limit. The direction
    is kept; only the size is capped.

LEARNING-RATE SCHEDULE: WARMUP, THEN COSINE DECAY
      lr
       |     ______
       |    /      ``--.
       |   /             `.
       |  /                `-.___
       |_/________________________ step
       warmup   cosine decay to min_lr
    Warmup: at the start Adam's averages are unreliable, so we begin with
    tiny steps and grow them. Decay: near the end, smaller steps let the model
    settle into a good spot instead of bouncing around it.

HOW TO RUN THE DEMO
    python step08_optimizer.py
    Next: step09_train.py
===============================================================================
"""
import math

import numpy as np


class AdamW:
    def __init__(self, model, lr=1e-3, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1):
        self.model = model
        self.lr = lr
        self.beta1, self.beta2 = betas   # how long the averages remember (0.9 ~ last 10 steps)
        self.eps = eps                   # avoids dividing by zero
        self.wd = weight_decay
        self.t = 0                       # number of steps taken so far

        # One m and one v array per parameter, same shape, starting at zero.
        self.m = {name: np.zeros_like(layer.params[key]) for name, layer, key in model.named_parameters()}
        self.v = {name: np.zeros_like(layer.params[key]) for name, layer, key in model.named_parameters()}

    def step(self, lr=None):
        lr = self.lr if lr is None else lr
        self.t += 1
        correction1 = 1 - self.beta1 ** self.t
        correction2 = 1 - self.beta2 ** self.t

        for name, layer, key in self.model.named_parameters():
            w = layer.params[key]
            g = layer.grads[key]
            m, v = self.m[name], self.v[name]

            # Update the running averages IN PLACE (the "[...] =" form writes
            # into the existing array instead of making a new one).
            m[...] = self.beta1 * m + (1 - self.beta1) * g
            v[...] = self.beta2 * v + (1 - self.beta2) * g * g

            if w.ndim == 2:                      # matrices only
                w *= 1 - lr * self.wd            # weight decay

            m_hat = m / correction1              # bias-corrected averages
            v_hat = v / correction2
            w -= lr * m_hat / (np.sqrt(v_hat) + self.eps)

    # Saving and restoring the optimizer's memory, for checkpoints.
    def state_dict(self):
        state = {"adam.t": self.t}
        for name in self.m:
            state[f"adam.m.{name}"] = self.m[name]
            state[f"adam.v.{name}"] = self.v[name]
        return state

    def load_state_dict(self, state):
        self.t = int(state["adam.t"])
        for name in self.m:
            self.m[name][...] = state[f"adam.m.{name}"]
            self.v[name][...] = state[f"adam.v.{name}"]


def clip_grad_norm(model, max_norm):
    """Scale all gradients down together if their total length exceeds max_norm.
    Returns the length before clipping (useful to print: spikes mean trouble)."""
    grads = [layer.grads[key] for _, layer, key in model.named_parameters()]
    total = math.sqrt(sum(float((g * g).sum()) for g in grads))
    if total > max_norm:
        for g in grads:
            g *= max_norm / total
    return total


def lr_at(step, max_lr, min_lr, warmup, total):
    """The learning rate to use at a given step."""
    if step < warmup:
        return max_lr * (step + 1) / warmup                      # straight line up
    progress = (step - warmup) / max(1, total - warmup)          # 0 -> 1 over the decay
    progress = min(progress, 1.0)
    cosine = 0.5 * (1 + math.cos(math.pi * progress))            # 1 -> 0, smoothly
    return min_lr + (max_lr - min_lr) * cosine


# --------------------------------------------------------------------- demo
if __name__ == "__main__":
    print("Learning-rate schedule (warmup 500, 20,000 steps, max 1e-3, min 1e-4):")
    for s in (0, 250, 499, 1000, 5000, 10000, 15000, 19999):
        print(f"  step {s:6d}: {lr_at(s, 1e-3, 1e-4, 500, 20_000):.2e}")

    # Adam on a toy problem: find w that minimizes (w - target)^2,
    # with one coordinate whose gradient is 1000x bigger than the others.
    from step04_layers import Layer

    class Toy(Layer):
        def __init__(self):
            super().__init__()
            self.params = {"w": np.zeros(3, np.float32)}

    toy, target = Toy(), np.array([1.0, -2.0, 3.0], np.float32)
    weights = np.array([1.0, 1.0, 1000.0], np.float32)   # badly scaled problem
    opt = AdamW(toy, lr=0.1, weight_decay=0.0)
    for _ in range(300):
        toy.zero_grad()
        toy.grads["w"] += 2 * weights * (toy.params["w"] - target)
        opt.step()
    print(f"\nAdam after 300 steps: w = {np.round(toy.params['w'], 3)}  (target {target})")
    print("All three coordinates arrive, even though one gradient is 1000x larger.")

"""
2. DEEP LEARNING (DL), written from scratch with NumPy only (backpropagation done by hand).
Section numbers match AI_ML_DL_RL_Outline.docx.

Run everything:        python 2_deep_learning_numpy.py
Run one section:       python 2_deep_learning_numpy.py 2.2

Skipped (too much code for NumPy only): batch normalization, CNN training (2.4 shows the
convolution forward pass only), LSTM, GRU, full Transformer, VAE, diffusion models, LLMs.
"""
import sys

import numpy as np

rng = np.random.default_rng(0)
EXAMPLES = {}


def example(number, name):
    def wrap(func):
        EXAMPLES[number] = (name, func)
        return func
    return wrap


# ============================================================
# A TINY NEURAL NETWORK LIBRARY: each layer has forward() and backward()
# ============================================================
class Dense:
    """Fully connected layer: output = input @ W + b."""
    def __init__(self, n_in, n_out):
        self.W = rng.normal(0, np.sqrt(2 / n_in), (n_in, n_out))  # He initialization
        self.b = np.zeros(n_out)

    def forward(self, x, train=True):
        self.x = x
        return x @ self.W + self.b

    def backward(self, grad):
        self.dW, self.db = self.x.T @ grad, grad.sum(0)
        return grad @ self.W.T  # gradient for the previous layer

    def params(self):
        return [(self.W, self.dW), (self.b, self.db)]


class ReLU:
    def forward(self, x, train=True):
        self.mask = x > 0
        return x * self.mask

    def backward(self, grad):
        return grad * self.mask

    def params(self):
        return []


class Tanh:
    def forward(self, x, train=True):
        self.out = np.tanh(x)
        return self.out

    def backward(self, grad):
        return grad * (1 - self.out ** 2)

    def params(self):
        return []


class Dropout:
    def __init__(self, p):
        self.p = p

    def forward(self, x, train=True):
        if not train:
            return x
        self.mask = (rng.random(x.shape) > self.p) / (1 - self.p)  # switch off neurons at random
        return x * self.mask

    def backward(self, grad):
        return grad * self.mask

    def params(self):
        return []


class Sequential:
    def __init__(self, *layers):
        self.layers = layers

    def forward(self, x, train=True):
        for layer in self.layers:
            x = layer.forward(x, train)
        return x

    def backward(self, grad):
        for layer in reversed(self.layers):  # backpropagation: last layer first
            grad = layer.backward(grad)
        return grad

    def params(self):
        return [p for layer in self.layers for p in layer.params()]


def softmax(z):
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def cross_entropy(logits, y):
    p = softmax(logits)
    loss = -np.mean(np.log(p[np.arange(len(y)), y] + 1e-12))
    grad = p.copy()
    grad[np.arange(len(y)), y] -= 1  # neat fact: gradient of softmax + cross-entropy = p - one_hot(y)
    return loss, grad / len(y)


def mse(pred, target):
    return np.mean((pred - target) ** 2), 2 * (pred - target) / pred.size


# ---------- optimizers ----------
class SGD:
    def __init__(self, lr=0.01, momentum=0.0, weight_decay=0.0):
        self.lr, self.momentum, self.wd, self.v = lr, momentum, weight_decay, {}

    def step(self, params):
        for i, (p, g) in enumerate(params):
            self.v[i] = self.momentum * self.v.get(i, 0) - self.lr * (g + self.wd * p)
            p += self.v[i]


class AdaGrad:
    def __init__(self, lr=0.01):
        self.lr, self.s = lr, {}

    def step(self, params):
        for i, (p, g) in enumerate(params):
            self.s[i] = self.s.get(i, 0) + g ** 2  # running SUM of squared gradients: only grows
            p -= self.lr * g / (np.sqrt(self.s[i]) + 1e-8)


class RMSprop:
    def __init__(self, lr=1e-3, decay=0.9):
        self.lr, self.decay, self.s = lr, decay, {}

    def step(self, params):
        for i, (p, g) in enumerate(params):
            self.s[i] = self.decay * self.s.get(i, 0) + (1 - self.decay) * g ** 2  # recent AVERAGE instead
            p -= self.lr * g / (np.sqrt(self.s[i]) + 1e-8)  # divide by recent gradient size


class Adam:
    """weight_decay here is classic L2: added to the gradient, so it gets rescaled with it."""
    def __init__(self, lr=1e-3, beta1=0.9, beta2=0.999, weight_decay=0.0):
        self.lr, self.b1, self.b2, self.wd, self.m, self.v, self.t = lr, beta1, beta2, weight_decay, {}, {}, 0

    def step(self, params):
        self.t += 1
        for i, (p, g) in enumerate(params):
            g = g + self.wd * p
            self.m[i] = self.b1 * self.m.get(i, 0) + (1 - self.b1) * g        # momentum
            self.v[i] = self.b2 * self.v.get(i, 0) + (1 - self.b2) * g ** 2   # RMSprop part
            m_hat, v_hat = self.m[i] / (1 - self.b1 ** self.t), self.v[i] / (1 - self.b2 ** self.t)
            p -= self.lr * m_hat / (np.sqrt(v_hat) + 1e-8)


class AdamW(Adam):
    """Adam with decoupled weight decay: shrinks the weights directly, outside the adaptive step."""
    def step(self, params):
        wd, self.wd = self.wd, 0.0
        super().step(params)
        self.wd = wd
        for p, _ in params:
            p -= self.lr * wd * p


def train(model, X, y, loss_fn, optimizer, epochs=100, batch=32):
    for _ in range(epochs):
        for idx in np.array_split(rng.permutation(len(X)), max(len(X) // batch, 1)):
            _, grad = loss_fn(model.forward(X[idx]), y[idx])
            model.backward(grad)
            optimizer.step(model.params())


def accuracy(model, X, y):
    return np.mean(model.forward(X, train=False).argmax(1) == y)


# ---------- data ----------
def make_spirals(n_per_class=150, classes=3, seed=0):
    """Three interleaved spiral arms: impossible for a straight line, easy for a neural net."""
    r = np.random.default_rng(seed)
    X, y = [], []
    for c in range(classes):
        t = np.linspace(0.2, 1, n_per_class)
        angle = c * 2 * np.pi / classes + t * 4 + r.normal(0, 0.2, n_per_class)
        X.append(np.c_[t * np.sin(angle), t * np.cos(angle)])
        y += [c] * n_per_class
    X, y = np.vstack(X), np.array(y)
    idx = r.permutation(len(y))
    cut = int(0.75 * len(y))
    return X[idx[:cut]], X[idx[cut:]], y[idx[:cut]], y[idx[cut:]]


def spiral_net():
    return Sequential(Dense(2, 64), ReLU(), Dense(64, 64), ReLU(), Dense(64, 3))


# ============================================================
# 2.1  ANN (ARTIFICIAL NEURAL NETWORK)
# ============================================================
@example("2.1.1", "Perceptron (a single neuron)")
def perceptron():
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    y = np.array([0, 0, 0, 1])  # logical AND
    w, b = np.zeros(2), 0.0
    for _ in range(10):
        for xi, target in zip(X, y):
            error = target - int(xi @ w + b > 0)
            w, b = w + 0.1 * error * xi, b + 0.1 * error
    print(f"    Learned AND gate: weights = {w}, bias = {b:.1f}")
    print(f"    Predictions for {X.tolist()} -> {[int(xi @ w + b > 0) for xi in X]}")


@example("2.1.2", "MLP (Multi-Layer Perceptron) on 3 spirals")
def mlp():
    X_tr, X_te, y_tr, y_te = make_spirals()
    model = spiral_net()
    print(f"    Weights and biases to learn: {sum(l.W.size + l.b.size for l in model.layers if isinstance(l, Dense)):,}")
    train(model, X_tr, y_tr, cross_entropy, Adam(lr=0.01), epochs=200)
    print(f"    Test accuracy = {accuracy(model, X_te, y_te):.3f}  (a straight-line model scores about 0.33-0.50 here)")


@example("2.1.4", "Activation Functions")
def activations():
    x = np.array([-2.0, -0.5, 0.0, 0.5, 2.0])
    gelu = 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3)))
    print(f"    input    {x.tolist()}")
    for name, values in [("Sigmoid", 1 / (1 + np.exp(-x))), ("Tanh", np.tanh(x)), ("ReLU", np.maximum(0, x)), ("GELU", gelu)]:
        print(f"    {name:<8} {np.round(values, 3).tolist()}")
    print(f"    Softmax  {np.round(softmax(x[None])[0], 3).tolist()}  (sums to 1, used for class probabilities)")


@example("2.1.6", "Backpropagation (checked against numerical gradients)")
def backprop_check():
    X, y = rng.normal(size=(5, 2)), np.array([0, 1, 2, 1, 0])
    model = Sequential(Dense(2, 4), Tanh(), Dense(4, 3))
    _, grad = cross_entropy(model.forward(X), y)
    model.backward(grad)
    W, dW = model.layers[0].W, model.layers[0].dW
    print("    weight      backprop    numerical (nudge the weight by 0.00001)")
    for i, j in [(0, 0), (1, 2), (0, 3)]:
        original = W[i, j]
        W[i, j] = original + 1e-5
        loss_up, _ = cross_entropy(model.forward(X), y)
        W[i, j] = original - 1e-5
        loss_down, _ = cross_entropy(model.forward(X), y)
        W[i, j] = original
        print(f"    W[{i},{j}]   {dW[i, j]:+.6f}   {(loss_up - loss_down) / 2e-5:+.6f}")
    print("    Matching numbers prove the hand-written backward() math is correct.")


# ============================================================
# 2.2  TRAINING DEEP NETWORKS
# ============================================================
def optimizer_run(opt, epochs=40, batch=32, after_epoch=None):
    """Train a fresh spiral net with the same starting weights, so optimizers can be compared fairly."""
    global rng
    X_tr, X_te, y_tr, y_te = make_spirals()
    rng = np.random.default_rng(0)
    model = spiral_net()
    for epoch in range(1, epochs + 1):
        train(model, X_tr, y_tr, cross_entropy, opt, epochs=1, batch=batch)
        if after_epoch:
            after_epoch(epoch, model)
    return accuracy(model, X_te, y_te)


def print_step_sizes(opt):
    """Print the typical step-size multiplier an adaptive optimizer gives the first layer's weights.
    Median, not mean: weights of "dead" ReLU neurons get no gradient, so their multiplier is huge."""
    def report(epoch, model):
        if epoch in (1, 10, 40, 100):
            print(f"      epoch {epoch:>3}: typical step-size multiplier = {np.median(opt.lr / (np.sqrt(opt.s[0]) + 1e-8)):.4f}")
    return report


@example("2.2.2.1", "SGD (Stochastic Gradient Descent): small random batches vs. the full dataset")
def sgd():
    for batch, label in [(len(make_spirals()[0]), "full dataset per step (plain gradient descent)"),
                         (32, "batches of 32 (SGD)")]:
        print(f"    {label:<48} accuracy after 40 epochs = {optimizer_run(SGD(lr=0.05), batch=batch):.3f}")
    print("    Same number of passes over the data, but SGD takes ~10x more (noisier) steps, so it learns faster.")


@example("2.2.2.2", "Momentum: SGD with and without a rolling speed")
def momentum():
    for m in [0.0, 0.9]:
        print(f"    momentum = {m}   accuracy after 40 epochs = {optimizer_run(SGD(lr=0.05, momentum=m)):.3f}")


@example("2.2.2.3", "AdaGrad (Adaptive Gradient): the step size keeps shrinking")
def adagrad():
    opt = AdaGrad(lr=0.05)
    acc = optimizer_run(opt, epochs=100, after_epoch=print_step_sizes(opt))
    print(f"    Test accuracy after 100 epochs = {acc:.3f}  (steps shrink because the sum of squared gradients only grows)")


@example("2.2.2.4", "RMSprop (Root Mean Square Propagation): the step size does not shrink to zero")
def rmsprop():
    opt = RMSprop(lr=0.003)
    acc = optimizer_run(opt, epochs=100, after_epoch=print_step_sizes(opt))
    print(f"    Test accuracy after 100 epochs = {acc:.3f}")
    print("    RMSprop uses a recent average instead of AdaGrad's growing sum, so the multiplier can go back up:")
    print("    as the model settles, gradients get tiny and RMSprop enlarges the steps to keep learning.")


@example("2.2.2.5", "Adam (Adaptive Moment Estimation): Momentum + RMSprop + bias correction")
def adam():
    g, b1 = 2.0, 0.9
    m = (1 - b1) * g  # the momentum average after the first step starts at 0, so it is far too small
    print(f"    Bias correction: true gradient = {g}, raw average after step 1 = {m:.1f}, "
          f"corrected = {m / (1 - b1):.1f}")
    for name, opt in [("SGD", SGD(lr=0.05)), ("SGD + Momentum", SGD(lr=0.05, momentum=0.9)),
                      ("RMSprop", RMSprop(lr=0.003)), ("Adam", Adam(lr=0.005))]:
        print(f"    {name:<15} accuracy after 40 epochs = {optimizer_run(opt):.3f}")


@example("2.2.2.6", "AdamW (Adam with Decoupled Weight Decay) vs. Adam + L2")
def adamw():
    for wd in [0.001, 0.01, 0.1]:
        for name, opt in [("Adam + L2 (coupled)", Adam(lr=0.005, weight_decay=wd)),
                          ("AdamW (decoupled)", AdamW(lr=0.005, weight_decay=wd))]:
            sizes = {}
            acc = optimizer_run(opt, epochs=100, after_epoch=lambda e, model: sizes.update(
                w=np.sqrt(sum((l.W ** 2).sum() for l in model.layers if isinstance(l, Dense)))))
            print(f"    weight decay {wd:<6} {name:<20} test accuracy = {acc:.3f}   total weight size = {sizes['w']:.1f}")
    print("    In Adam + L2 the penalty goes through Adam's adaptive scaling, so its real strength is unpredictable:")
    print("    at 0.1 it crushes the weights and the network fails. AdamW shrinks every weight by the same small")
    print("    fraction (learning rate x weight decay) each step, so the setting behaves predictably.")


@example("2.2.3", "Learning Rate (too small, good, too big)")
def learning_rate():
    X_tr, X_te, y_tr, y_te = make_spirals()
    global rng
    for lr in [1e-5, 1e-2, 5.0]:
        rng = np.random.default_rng(0)
        model = spiral_net()
        with np.errstate(all="ignore"):
            train(model, X_tr, y_tr, cross_entropy, Adam(lr=lr), epochs=40)
            print(f"    lr = {lr:<6} accuracy = {accuracy(model, X_te, y_te):.3f}")


# ============================================================
# 2.3  REGULARIZATION
# ============================================================
@example("2.3", "Dropout + Weight Decay (L2) + Early Stopping")
def regularization():
    X_tr, X_te, y_tr, y_te = make_spirals()
    X_fit, X_val, y_fit, y_val = X_tr[:250], X_tr[250:], y_tr[:250], y_tr[250:]
    model = Sequential(Dense(2, 128), ReLU(), Dropout(0.2), Dense(128, 128), ReLU(), Dropout(0.2), Dense(128, 3))
    optimizer = AdamW(lr=0.01, weight_decay=1e-4)
    best, best_weights, patience = 0, None, 0
    for epoch in range(500):
        train(model, X_fit, y_fit, cross_entropy, optimizer, epochs=1)
        val_acc = accuracy(model, X_val, y_val)
        if val_acc > best:
            best, best_weights, patience = val_acc, [p.copy() for p, _ in model.params()], 0
        else:
            patience += 1
        if patience == 30:  # no improvement for 30 epochs: stop
            print(f"    Early stopping at epoch {epoch + 1} (best validation accuracy {best:.3f})")
            break
    for (p, _), saved in zip(model.params(), best_weights):
        p[...] = saved  # restore the best weights
    print(f"    Test accuracy = {accuracy(model, X_te, y_te):.3f}")


# ============================================================
# 2.4  CNN (CONVOLUTIONAL NEURAL NETWORK): forward pass only
# ============================================================
@example("2.4", "Convolution and Pooling (the core CNN operations)")
def convolution():
    image = np.zeros((8, 8))
    image[2:6, 2:6] = 1  # a white square on a black background
    edge_filter = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]])  # detects vertical edges
    windows = np.lib.stride_tricks.sliding_window_view(image, (3, 3))  # every 3x3 patch
    feature_map = np.einsum("ijkl,kl->ij", windows, edge_filter)        # slide the filter over the image
    pooled = feature_map.reshape(3, 2, 3, 2).max(axis=(1, 3))          # 2x2 max pooling: 6x6 -> 3x3
    show = lambda m: "\n".join("      " + " ".join(f"{v:+.0f}".replace("+0", " 0") for v in row) for row in m)
    print(f"    Input image (1 = white):\n{show(image)}")
    print(f"    After vertical-edge filter (+ = left edge, - = right edge):\n{show(feature_map)}")
    print(f"    After 2x2 max pooling:\n{show(pooled)}")
    print("    (A real CNN learns these filter numbers during training; that backward pass is skipped here.)")


# ============================================================
# 2.5  RNN (RECURRENT NEURAL NETWORK) with BPTT (Backpropagation Through Time)
# ============================================================
@example("2.5.0", "RNN predicting the next value of a sine wave")
def rnn():
    steps, H = 20, 16
    t = np.linspace(0, 60, 620)
    wave = np.sin(t) + rng.normal(0, 0.05, len(t))
    X = np.array([wave[i:i + steps] for i in range(600)])[..., None]  # (samples, steps, 1)
    y = wave[steps:steps + 600, None]
    X_tr, X_te, y_tr, y_te = X[:480], X[480:], y[:480], y[480:]
    Wx, Wh, b = rng.normal(0, 0.3, (1, H)), rng.normal(0, 0.3, (H, H)), np.zeros(H)
    Wy, by = rng.normal(0, 0.3, (H, 1)), np.zeros(1)
    grads = [np.zeros_like(p) for p in (Wx, Wh, b, Wy, by)]
    optimizer = Adam(lr=0.01)

    def forward(X):
        hs = [np.zeros((len(X), H))]
        for step in range(steps):  # the same weights are reused at every time step
            hs.append(np.tanh(X[:, step] @ Wx + hs[-1] @ Wh + b))
        return hs, hs[-1] @ Wy + by

    for epoch in range(30):
        for idx in np.array_split(rng.permutation(480), 15):
            hs, pred = forward(X_tr[idx])
            dy = 2 * (pred - y_tr[idx]) / len(idx)
            dWx, dWh, db = np.zeros_like(Wx), np.zeros_like(Wh), np.zeros_like(b)
            dWy, dby = hs[-1].T @ dy, dy.sum(0)
            dh = dy @ Wy.T
            for step in reversed(range(steps)):  # walk backward through time
                dz = dh * (1 - hs[step + 1] ** 2)
                dWx += X_tr[idx][:, step].T @ dz
                dWh += hs[step].T @ dz
                db += dz.sum(0)
                dh = dz @ Wh.T
            new = [np.clip(g, -1, 1) for g in (dWx, dWh, db, dWy, dby)]  # gradient clipping
            for g, n in zip(grads, new):
                g[...] = n
            optimizer.step(list(zip((Wx, Wh, b, Wy, by), grads)))
    _, pred = forward(X_te)
    print(f"    Next-value prediction RMSE = {np.sqrt(np.mean((pred - y_te) ** 2)):.3f}  (sine wave ranges -1 to 1)")


# ============================================================
# 2.6  TRANSFORMERS: the attention mechanism
# ============================================================
@example("2.6.1", "Attention (scaled dot-product)")
def attention():
    words = ["the", "stock", "price", "rose"]
    r = np.random.default_rng(1)
    embeddings = r.normal(size=(4, 8))
    Wq, Wk, Wv = (r.normal(size=(8, 8)) for _ in range(3))
    Q, K, V = embeddings @ Wq, embeddings @ Wk, embeddings @ Wv  # queries, keys, values
    weights = softmax(Q @ K.T / np.sqrt(8))
    output = weights @ V
    print("    Attention weights (rows = word looking, columns = word looked at):")
    print("              " + "".join(f"{w:>8}" for w in words))
    for w, row in zip(words, weights):
        print(f"    {w:>8}  " + "".join(f"{v:8.2f}" for v in row))
    print(f"    Output shape = {output.shape} (each word now mixes in context from the others)")


# ============================================================
# 2.8  GENERATIVE MODELS
# ============================================================
@example("2.8.1", "Autoencoder (compress 10 numbers to 2 and back)")
def autoencoder():
    latent = rng.normal(size=(500, 2))
    X = np.tanh(latent @ rng.normal(size=(2, 10)))  # 10D data that secretly has only 2D of information
    encoder = [Dense(10, 16), Tanh(), Dense(16, 2)]
    decoder = [Dense(2, 16), Tanh(), Dense(16, 10)]
    model = Sequential(*encoder, *decoder)
    before, _ = mse(model.forward(X), X)
    train(model, X, X, mse, Adam(lr=0.01), epochs=200)  # the target is the input itself
    after, _ = mse(model.forward(X), X)
    print(f"    Reconstruction error: before training = {before:.4f}, after = {after:.4f}")


@example("2.8.3", "GAN (Generative Adversarial Network): learn a bell curve")
def gan():
    sigmoid = lambda z: 1 / (1 + np.exp(-z))
    G = Sequential(Dense(1, 16), ReLU(), Dense(16, 1))            # generator: noise -> fake sample
    D = Sequential(Dense(1, 16), ReLU(), Dense(16, 1))            # discriminator: sample -> "real?" score
    opt_g, opt_d = Adam(lr=1e-3), Adam(lr=1e-3)
    for _ in range(4000):
        real = rng.normal(4.0, 1.5, (64, 1))                      # real data: mean 4, std 1.5
        fake = G.forward(rng.normal(size=(64, 1)))
        both, labels = np.vstack([real, fake]), np.r_[np.ones(64), np.zeros(64)][:, None]
        D.backward((sigmoid(D.forward(both)) - labels) / 128)    # teach D: real = 1, fake = 0
        opt_d.step(D.params())
        fake = G.forward(rng.normal(size=(64, 1)))
        grad_fake = D.backward((sigmoid(D.forward(fake)) - 1) / 64)  # how should fakes change to fool D?
        G.backward(grad_fake)
        opt_g.step(G.params())
    samples = G.forward(rng.normal(size=(5000, 1)))
    print(f"    Real data:      mean = 4.00, std = 1.50")
    print(f"    Generated data: mean = {samples.mean():.2f}, std = {samples.std():.2f}")


# ============================================================
# 2.9  GNN (GRAPH NEURAL NETWORK)
# ============================================================
@example("2.9.1", "GCN (Graph Convolutional Network)")
def gcn():
    n = 20
    A = np.zeros((n, n))
    for group in (range(0, 10), range(10, 20)):  # two friend groups, one link between them
        for i in group:
            for j in group:
                if i < j and rng.random() < 0.5:
                    A[i, j] = A[j, i] = 1
    A[0, 10] = A[10, 0] = 1
    labels = np.array([0] * 10 + [1] * 10)
    A_hat = A + np.eye(n)
    d = np.diag(1 / np.sqrt(A_hat.sum(1)))
    A_norm = d @ A_hat @ d  # normalized adjacency: "average over my neighbors"
    X = np.eye(n)
    W1, W2 = rng.normal(0, 0.5, (n, 8)), rng.normal(0, 0.5, (8, 2))
    known = np.array([0, 10])  # only ONE labeled person per group
    for _ in range(200):
        AX = A_norm @ X
        Z1 = AX @ W1
        H1 = np.maximum(0, Z1)
        AH = A_norm @ H1
        out = AH @ W2
        _, g = cross_entropy(out[known], labels[known])
        d_out = np.zeros_like(out)
        d_out[known] = g
        dW2 = AH.T @ d_out
        dZ1 = (A_norm.T @ d_out @ W2.T) * (Z1 > 0)
        W2 -= 0.5 * dW2
        W1 -= 0.5 * (AX.T @ dZ1)
    print(f"    From 2 labeled people, the GCN classified all 20 with accuracy = {np.mean(out.argmax(1) == labels):.2f}")


def main():
    prefix = sys.argv[1] if len(sys.argv) > 1 else ""
    selected = [n for n in EXAMPLES if n == prefix or n.startswith(prefix + ".") or not prefix]
    if not selected:
        print(f"No example numbered {prefix}. Available: {', '.join(EXAMPLES)}")
        return
    for number in selected:
        name, func = EXAMPLES[number]
        print(f"\n{number}  {name}")
        func()


if __name__ == "__main__":
    main()

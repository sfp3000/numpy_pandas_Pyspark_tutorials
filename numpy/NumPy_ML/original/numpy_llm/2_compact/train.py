"""Step 3: train the GPT on data/train.npy. Resumes from data/ckpt.npz if it exists."""
import time
from pathlib import Path

import numpy as np

from layers import cross_entropy
from model import GPT, GPTConfig, load_checkpoint, save_checkpoint
from optim import AdamW, clip_grad_norm, lr_at

DATA = Path(__file__).parent / "data"
CKPT = DATA / "ckpt.npz"
CONFIG = GPTConfig(vocab_size=4096, block_size=128, n_layer=4, n_head=4, d_model=256)
BATCH_SIZE, MAX_STEPS, WARMUP_STEPS = 16, 20_000, 500
MAX_LR, MIN_LR, WEIGHT_DECAY, GRAD_CLIP = 1e-3, 1e-4, 0.1, 1.0
LOG_EVERY, EVAL_EVERY, EVAL_BATCHES, SAVE_EVERY = 10, 250, 20, 1000


def get_batch(data, batch_size, block_size, rng):
    """Random windows of tokens; the targets are the inputs shifted one position left."""
    ix = rng.integers(0, len(data) - block_size - 1, batch_size)
    x = np.stack([data[i:i + block_size] for i in ix]).astype(np.int64)
    y = np.stack([data[i + 1:i + block_size + 1] for i in ix]).astype(np.int64)
    return x, y


def evaluate(model, data, rng):
    batches = (get_batch(data, BATCH_SIZE, model.cfg.block_size, rng) for _ in range(EVAL_BATCHES))
    return float(np.mean([cross_entropy(model.forward(x), y)[0] for x, y in batches]))


def train_step(model, opt, x, y, lr):
    loss, dlogits = cross_entropy(model.forward(x), y)
    model.zero_grad()
    model.backward(dlogits)
    norm = clip_grad_norm(model, GRAD_CLIP)
    opt.step(lr)
    return loss, norm


def main():
    train = np.load(DATA / "train.npy", mmap_mode="r")
    val = np.load(DATA / "val.npy", mmap_mode="r")
    rng = np.random.default_rng(0)
    if CKPT.exists():
        model, step, state = load_checkpoint(CKPT)
        opt = AdamW(model, weight_decay=WEIGHT_DECAY)
        opt.load_state_dict(state)
        print(f"resumed from step {step}")
    else:
        model, step = GPT(CONFIG), 0
        opt = AdamW(model, weight_decay=WEIGHT_DECAY)
    print(f"{model.num_params():,} parameters, {len(train):,} training tokens")

    t0 = time.perf_counter()
    while step < MAX_STEPS:
        lr = lr_at(step, MAX_LR, MIN_LR, WARMUP_STEPS, MAX_STEPS)
        loss, norm = train_step(model, opt, *get_batch(train, BATCH_SIZE, model.cfg.block_size, rng), lr)
        step += 1
        if step % LOG_EVERY == 0:
            dt, t0 = (time.perf_counter() - t0) / LOG_EVERY, time.perf_counter()
            print(f"step {step:6d}  loss {loss:.3f}  grad norm {norm:5.2f}  lr {lr:.1e}  {dt:.2f} s/step")
        if step % EVAL_EVERY == 0:
            print(f"step {step:6d}  validation loss {evaluate(model, val, rng):.3f}")
        if step % SAVE_EVERY == 0 or step == MAX_STEPS:
            save_checkpoint(CKPT, model, opt, step)


if __name__ == "__main__":
    main()

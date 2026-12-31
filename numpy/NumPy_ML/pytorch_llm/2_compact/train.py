"""Step 3: train the GPT on data/train.npy. Uses the GPU if available; resumes from data/ckpt.pt."""
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from model import GPT, GPTConfig

DATA = Path(__file__).parent / "data"
CKPT = DATA / "ckpt.pt"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CONFIG = GPTConfig(vocab_size=4096, block_size=256, n_layer=6, n_head=6, d_model=384, dropout=0.1)
BATCH_SIZE, MAX_STEPS, WARMUP_STEPS = 32, 20_000, 500
MAX_LR, MIN_LR, WEIGHT_DECAY, GRAD_CLIP = 6e-4, 6e-5, 0.1, 1.0
LOG_EVERY, EVAL_EVERY, EVAL_BATCHES, SAVE_EVERY = 10, 250, 20, 1000


def get_batch(data, batch_size, block_size, device):
    """Random windows of tokens; the targets are the inputs shifted one position left."""
    ix = torch.randint(len(data) - block_size - 1, (batch_size,)).tolist()
    x = np.stack([data[i:i + block_size] for i in ix]).astype(np.int64)
    y = np.stack([data[i + 1:i + block_size + 1] for i in ix]).astype(np.int64)
    return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)


def lr_at(step, max_lr, min_lr, warmup, total):
    """Linear warmup, then cosine decay from max_lr down to min_lr."""
    if step < warmup:
        return max_lr * (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return min_lr + 0.5 * (max_lr - min_lr) * (1 + math.cos(math.pi * progress))


@torch.no_grad()
def evaluate(model, data):
    model.eval()
    losses = [model(*get_batch(data, BATCH_SIZE, model.cfg.block_size, DEVICE))[1].item()
              for _ in range(EVAL_BATCHES)]
    model.train()
    return sum(losses) / len(losses)


def train_step(model, opt, x, y, lr):
    for group in opt.param_groups:
        group["lr"] = lr
    _, loss = model(x, y)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
    opt.step()
    return loss.item(), norm.item()


def save_checkpoint(path, model, opt, step):
    tmp = path.with_suffix(".tmp")
    torch.save({"config": asdict(model.cfg), "model": model.state_dict(),
                "optimizer": opt.state_dict(), "step": step}, tmp)
    tmp.replace(path)


def main():
    torch.manual_seed(0)
    train = np.load(DATA / "train.npy", mmap_mode="r")
    val = np.load(DATA / "val.npy", mmap_mode="r")
    ckpt = torch.load(CKPT, map_location=DEVICE) if CKPT.exists() else None
    model = GPT(GPTConfig(**ckpt["config"]) if ckpt else CONFIG).to(DEVICE)
    opt = model.configure_optimizer(MAX_LR, WEIGHT_DECAY)
    step = 0
    if ckpt:
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["optimizer"])
        step = ckpt["step"]
        print(f"resumed from step {step}")
    print(f"{model.num_params():,} parameters on {DEVICE}, {len(train):,} training tokens")

    model.train()
    t0 = time.perf_counter()
    while step < MAX_STEPS:
        lr = lr_at(step, MAX_LR, MIN_LR, WARMUP_STEPS, MAX_STEPS)
        loss, norm = train_step(model, opt, *get_batch(train, BATCH_SIZE, model.cfg.block_size, DEVICE), lr)
        step += 1
        if step % LOG_EVERY == 0:
            dt, t0 = (time.perf_counter() - t0) / LOG_EVERY, time.perf_counter()
            print(f"step {step:6d}  loss {loss:.3f}  grad norm {norm:5.2f}  lr {lr:.1e}  {dt:.2f} s/step")
        if step % EVAL_EVERY == 0:
            print(f"step {step:6d}  validation loss {evaluate(model, val):.3f}")
        if step % SAVE_EVERY == 0 or step == MAX_STEPS:
            save_checkpoint(CKPT, model, opt, step)


if __name__ == "__main__":
    main()

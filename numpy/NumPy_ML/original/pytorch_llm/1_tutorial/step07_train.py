"""
===============================================================================
 STEP 7 of 8:  TRAINING  (optimizer, schedule, clipping, GPU, checkpoints)
===============================================================================

ONE TRAINING STEP
    1. x, y = get_batch(...)            random windows of text, on the GPU   (step 3)
    2. logits, loss = model(x, y)       forward pass and loss                (step 6)
    3. opt.zero_grad(); loss.backward() gradients for every weight           (autograd)
    4. clip_grad_norm_(...)             cap freak gradients
    5. opt.step()                       AdamW moves every weight a little
    Compare with the NumPy course: steps 3 and 5 used to be ~200 lines of our
    own code; here they are three built-in calls.

ADAMW AND WEIGHT DECAY
    torch.optim.AdamW keeps a running average of each weight's gradient and of
    its square, and steps by lr * average / sqrt(average of squares). Weight
    decay shrinks the weights a little every step. We give the optimizer two
    "parameter groups": matrices get decay 0.1, while biases and LayerNorm
    weights (1-D tensors) get none, because shrinking those only hurts.

LEARNING-RATE SCHEDULE
    Warmup (tiny steps growing for 500 steps), then cosine decay to 1/10.
    PyTorch has scheduler classes, but setting group["lr"] ourselves each
    step is simpler and shows exactly what happens.

GRADIENT CLIPPING
    torch.nn.utils.clip_grad_norm_ measures the length of all gradients
    together and scales them down if it is above 1.0. The trailing "_" in a
    PyTorch name means "changes its input in place".

THE GPU
    DEVICE is "cuda" when PyTorch can see an NVIDIA card, else "cpu". The
    model is moved once with model.to(DEVICE), each batch in get_batch().
    NOTE: a plain "pip install torch" on Windows gives a CPU-only build.
    For the GPU, install the CUDA build using the command from
    https://pytorch.org/get-started/locally/ (pick Windows, Pip, CUDA).

    Rough speed at the default size (12.3 M parameters, 32 x 256 tokens per
    step): about 10 s per step on a laptop CPU; on a GTX 1650 Ti-class GPU
    expect well under 1 s per step (an estimate, not measured here).
    If you get "CUDA out of memory", lower BATCH_SIZE.

CHECKPOINTS
    torch.save writes a dict holding the settings, model.state_dict() (every
    weight by name), opt.state_dict() (Adam's running averages) and the step.
    Stop with Ctrl+C at any time; the next run resumes from the last save.

HOW TO RUN
    python step07_train.py     (after step 3 has made train.npy and val.npy)
    Next: step08_generate.py
===============================================================================
"""
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from step03_prepare_data import get_batch
from step06_model import GPT, GPTConfig

# --- Settings ----------------------------------------------------------------
DATA = Path(__file__).parent / "data"
CKPT = DATA / "ckpt.pt"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

CONFIG = GPTConfig(vocab_size=4096, block_size=256, n_layer=6, n_head=6, d_model=384, dropout=0.1)

BATCH_SIZE = 32        # 32 windows x 256 tokens = 8,192 tokens per step
MAX_STEPS = 20_000
WARMUP_STEPS = 500
MAX_LR = 6e-4
MIN_LR = 6e-5
WEIGHT_DECAY = 0.1
GRAD_CLIP = 1.0

LOG_EVERY = 10
EVAL_EVERY = 250
EVAL_BATCHES = 20
SAVE_EVERY = 1000


def lr_at(step):
    """Warmup in a straight line, then cosine decay from MAX_LR to MIN_LR."""
    if step < WARMUP_STEPS:
        return MAX_LR * (step + 1) / WARMUP_STEPS
    progress = min(1.0, (step - WARMUP_STEPS) / max(1, MAX_STEPS - WARMUP_STEPS))
    return MIN_LR + (MAX_LR - MIN_LR) * 0.5 * (1 + math.cos(math.pi * progress))


def make_optimizer(model):
    decay, no_decay = [], []
    for p in model.parameters():
        (decay if p.dim() >= 2 else no_decay).append(p)
    groups = [{"params": decay, "weight_decay": WEIGHT_DECAY},
              {"params": no_decay, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=MAX_LR, betas=(0.9, 0.95))


@torch.no_grad()       # no gradients needed: faster and uses less memory
def evaluate(model, data):
    model.eval()                                   # dropout off
    losses = []
    for _ in range(EVAL_BATCHES):
        x, y = get_batch(data, BATCH_SIZE, model.cfg.block_size, DEVICE)
        _, loss = model(x, y)
        losses.append(loss.item())                 # .item(): tensor with one number -> float
    model.train()                                  # dropout back on
    return sum(losses) / len(losses)


def train_step(model, opt, x, y, lr):
    for group in opt.param_groups:
        group["lr"] = lr
    _, loss = model(x, y)                          # forward
    opt.zero_grad(set_to_none=True)                # forget last step's gradients
    loss.backward()                                # autograd: all gradients at once
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
    opt.step()                                     # AdamW update
    return loss.item(), norm.item()


def save_checkpoint(model, opt, step):
    state = {"config": asdict(model.cfg), "model": model.state_dict(),
             "optimizer": opt.state_dict(), "step": step}
    tmp = CKPT.with_suffix(".tmp")                 # write, then rename: a crash can't corrupt it
    torch.save(state, tmp)
    tmp.replace(CKPT)


def main():
    torch.manual_seed(0)
    train_data = np.load(DATA / "train.npy", mmap_mode="r")
    val_data = np.load(DATA / "val.npy", mmap_mode="r")

    # Resume if a checkpoint exists. map_location puts the tensors on our device.
    ckpt = torch.load(CKPT, map_location=DEVICE) if CKPT.exists() else None
    cfg = GPTConfig(**ckpt["config"]) if ckpt else CONFIG
    model = GPT(cfg).to(DEVICE)
    opt = make_optimizer(model)
    step = 0
    if ckpt:
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["optimizer"])
        step = ckpt["step"]
        print(f"Resuming from step {step}")
    print(f"Model: {model.num_params():,} parameters on {DEVICE}.  Training data: {len(train_data):,} tokens.")

    model.train()
    start = time.perf_counter()
    while step < MAX_STEPS:
        lr = lr_at(step)
        x, y = get_batch(train_data, BATCH_SIZE, cfg.block_size, DEVICE)
        loss, norm = train_step(model, opt, x, y, lr)
        step += 1

        if step % LOG_EVERY == 0:
            seconds = (time.perf_counter() - start) / LOG_EVERY
            start = time.perf_counter()
            print(f"step {step:6d} | loss {loss:6.3f} | grad norm {norm:5.2f} | lr {lr:.1e} | {seconds:.2f} s/step")

        if step % EVAL_EVERY == 0:
            print(f"step {step:6d} | validation loss {evaluate(model, val_data):.3f}")

        if step % SAVE_EVERY == 0 or step == MAX_STEPS:
            save_checkpoint(model, opt, step)
            print(f"saved {CKPT}")


if __name__ == "__main__":
    main()

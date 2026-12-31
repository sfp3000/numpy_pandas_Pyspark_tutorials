"""
===============================================================================
 STEP 9 of 10:  THE TRAINING LOOP
===============================================================================

ONE TRAINING STEP, IN FIVE LINES
    1. get a batch            x, y = random windows of text        (step 3)
    2. forward + loss         how wrong are the predictions?        (steps 4-6)
    3. backward               which way should each weight move?    (steps 4-6)
    4. clip                   cap freak gradients                   (step 8)
    5. optimizer step         move every weight a little            (step 8)
    Repeat 20,000 times.

WHAT TO WATCH WHILE IT RUNS
    * loss:  starts near log(4096) = 8.3 (random guessing) and should fall.
             Around 4-5 the model has learned common words; lower is better.
    * validation loss:  the same measurement on text it never trains on.
             If it stops falling while the training loss keeps going down,
             the model is memorizing ("overfitting").
    * grad norm:  should settle down. Repeated big spikes mean the learning
             rate is too high.
    * seconds per step:  everything runs on the CPU in NumPy, so expect
             about 2-3 seconds per step at the default size (all 20,000
             steps take roughly half a day).

CHECKPOINTS
    Every SAVE_EVERY steps we save the model AND the optimizer's memory to
    data/ckpt.npz. If you stop the script (Ctrl+C) and start it again, it
    carries on from the last checkpoint.

HOW TO RUN
    python step09_train.py      (after step 3 has made train.npy and val.npy)
    Next: step10_generate.py
===============================================================================
"""
import time
from pathlib import Path

import numpy as np

from step03_prepare_data import get_batch
from step04_layers import cross_entropy
from step06_model import GPT, GPTConfig, load_checkpoint, save_checkpoint
from step08_optimizer import AdamW, clip_grad_norm, lr_at

# --- Settings ----------------------------------------------------------------
DATA = Path(__file__).parent / "data"
CKPT = DATA / "ckpt.npz"

CONFIG = GPTConfig(vocab_size=4096, block_size=128, n_layer=4, n_head=4, d_model=256)

BATCH_SIZE = 16        # windows per step: 16 x 128 = 2,048 tokens per step
MAX_STEPS = 20_000
WARMUP_STEPS = 500
MAX_LR = 1e-3          # small models tolerate a bigger learning rate than large ones
MIN_LR = 1e-4
WEIGHT_DECAY = 0.1
GRAD_CLIP = 1.0

LOG_EVERY = 10         # print the training loss
EVAL_EVERY = 250       # measure the validation loss
EVAL_BATCHES = 20      # how many batches to average for that measurement
SAVE_EVERY = 1000      # write a checkpoint


def evaluate(model, data, rng):
    """Average loss over a few random batches. Forward only: nothing is learned."""
    losses = []
    for _ in range(EVAL_BATCHES):
        x, y = get_batch(data, BATCH_SIZE, model.cfg.block_size, rng)
        loss, _ = cross_entropy(model.forward(x), y)
        losses.append(loss)
    return float(np.mean(losses))


def train_step(model, opt, x, y, lr):
    logits = model.forward(x)                       # 2. forward
    loss, dlogits = cross_entropy(logits, y)        #    ... and the loss
    model.zero_grad()                               #    forget last step's gradients
    model.backward(dlogits)                         # 3. backward
    norm = clip_grad_norm(model, GRAD_CLIP)         # 4. clip
    opt.step(lr)                                    # 5. update the weights
    return loss, norm


def main():
    # mmap_mode="r" reads the token files straight from disk on demand,
    # instead of loading them all into memory.
    train_data = np.load(DATA / "train.npy", mmap_mode="r")
    val_data = np.load(DATA / "val.npy", mmap_mode="r")
    rng = np.random.default_rng(0)

    if CKPT.exists():
        model, step, state = load_checkpoint(CKPT)
        opt = AdamW(model, weight_decay=WEIGHT_DECAY)
        opt.load_state_dict(state)
        print(f"Resuming from step {step}")
    else:
        model = GPT(CONFIG)
        step = 0
        opt = AdamW(model, weight_decay=WEIGHT_DECAY)
    print(f"Model: {model.num_params():,} parameters.  Training data: {len(train_data):,} tokens.")

    start = time.perf_counter()
    while step < MAX_STEPS:
        lr = lr_at(step, MAX_LR, MIN_LR, WARMUP_STEPS, MAX_STEPS)
        x, y = get_batch(train_data, BATCH_SIZE, model.cfg.block_size, rng)   # 1. batch
        loss, norm = train_step(model, opt, x, y, lr)
        step += 1

        if step % LOG_EVERY == 0:
            seconds = (time.perf_counter() - start) / LOG_EVERY
            start = time.perf_counter()
            print(f"step {step:6d} | loss {loss:6.3f} | grad norm {norm:5.2f} | lr {lr:.1e} | {seconds:.2f} s/step")

        if step % EVAL_EVERY == 0:
            print(f"step {step:6d} | validation loss {evaluate(model, val_data, rng):.3f}")

        if step % SAVE_EVERY == 0 or step == MAX_STEPS:
            save_checkpoint(CKPT, model, opt, step)
            print(f"saved {CKPT}")


if __name__ == "__main__":
    main()

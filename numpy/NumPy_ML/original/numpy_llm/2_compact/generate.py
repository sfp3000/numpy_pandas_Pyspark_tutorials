"""Step 4: generate text from data/ckpt.npz, using a KV cache."""
import sys
from pathlib import Path

import numpy as np

from model import load_checkpoint
from tokenizer import Tokenizer

DATA = Path(__file__).parent / "data"
PROMPT = "A list in Python is"
N_TOKENS, TEMPERATURE, TOP_K, SEED = 200, 0.8, 40, 0


def sample(logits, temperature, top_k, rng):
    logits = logits.astype(np.float64) / temperature
    if top_k:
        logits[logits < np.sort(logits)[-top_k]] = -np.inf
    p = np.exp(logits - logits.max())
    return int(rng.choice(len(p), p=p / p.sum()))


def generate(model, ids, n_tokens, temperature=1.0, top_k=None, rng=None):
    """Append n_tokens to ids. When the cache reaches block_size, re-read the last half of the text."""
    rng = rng or np.random.default_rng()
    ids, T = list(ids), model.cfg.block_size
    kv, pos = None, 0
    for _ in range(n_tokens):
        if kv is None or pos == T:
            context = ids[-(T // 2):]
            kv = [{} for _ in model.blocks]
            logits = model.forward(np.array([context]), kv)
            pos = len(context)
        else:
            logits = model.forward(np.array([ids[-1:]]), kv, pos0=pos)
            pos += 1
        ids.append(sample(logits[0, -1], temperature, top_k, rng))
    return ids


def main():
    sys.stdout.reconfigure(errors="replace")  # the Windows console can't show every character
    model, step, _ = load_checkpoint(DATA / "ckpt.npz")
    tok = Tokenizer.load(DATA / "tokenizer.json")
    ids = generate(model, tok.encode(PROMPT), N_TOKENS, TEMPERATURE, TOP_K, np.random.default_rng(SEED))
    print(f"(model after {step} steps)\n{tok.decode(ids)}")


if __name__ == "__main__":
    main()

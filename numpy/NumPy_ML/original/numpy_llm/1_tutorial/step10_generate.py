"""
===============================================================================
 STEP 10 of 10:  GENERATE TEXT
===============================================================================

HOW A GPT WRITES
    It only ever predicts ONE next token. To write a paragraph we loop:
        1. run the model on the text so far
        2. take the scores (logits) at the LAST position
        3. pick a token from them
        4. append it to the text, and go back to 1

PICKING A TOKEN: TEMPERATURE AND TOP-K
    softmax(logits) gives a probability for every token. We then draw at random:
      * temperature: divide the logits by T before softmax.
            T < 1  sharper: safer, more repetitive text
            T = 1  the model's own probabilities
            T > 1  flatter: more surprising, more mistakes
      * top-k: keep only the k most likely tokens and draw among them. This
            cuts off the long tail of silly choices.
    Always taking the single most likely token ("greedy") tends to get stuck
    repeating the same phrase.

THE KV CACHE MAKES THIS FAST
    Without a cache, step 1 would re-run the model on the whole text for every
    new token. With the cache (see step 5) each attention layer remembers the
    keys and values of earlier tokens, so we only feed the one newest token.

    The model has position embeddings for block_size positions only. When the
    text reaches that length, we start a fresh cache from the last half of the
    text and carry on.

HOW TO RUN
    python step10_generate.py     (after step 9 has saved data/ckpt.npz)
===============================================================================
"""
import sys
from pathlib import Path

import numpy as np

from step02_tokenizer import Tokenizer
from step06_model import load_checkpoint

DATA = Path(__file__).parent / "data"
PROMPT = "A list in Python is"
N_TOKENS = 200
TEMPERATURE = 0.8
TOP_K = 40
SEED = 0          # change it to get a different text


def sample(logits, temperature, top_k, rng):
    """logits: (V,) scores for the next token -> one chosen token id."""
    logits = logits.astype(np.float64) / temperature
    if top_k:
        kth_best = np.sort(logits)[-top_k]
        logits[logits < kth_best] = -np.inf       # probability 0 after softmax
    probs = np.exp(logits - logits.max())
    probs /= probs.sum()
    return int(rng.choice(len(probs), p=probs))


def generate(model, ids, n_tokens, temperature=1.0, top_k=None, rng=None):
    """Append n_tokens new token ids to the list `ids` and return it."""
    rng = rng or np.random.default_rng()
    ids = list(ids)
    T = model.cfg.block_size
    kv = None       # the cache: one dict per block
    pos = 0         # how many positions the cache holds

    for _ in range(n_tokens):
        if kv is None or pos == T:
            # Start (or restart) the cache: run the recent text all at once.
            context = ids[-(T // 2):]
            kv = [{} for _ in model.blocks]
            logits = model.forward(np.array([context]), kv)
            pos = len(context)
        else:
            # Feed only the newest token, at the next position.
            logits = model.forward(np.array([ids[-1:]]), kv, pos0=pos)
            pos += 1
        ids.append(sample(logits[0, -1], temperature, top_k, rng))   # last position's scores
    return ids


def main():
    # The Windows console cannot show every character the model may produce.
    # errors="replace" prints a "?" for those instead of crashing.
    sys.stdout.reconfigure(errors="replace")

    model, step, _ = load_checkpoint(DATA / "ckpt.npz")
    tok = Tokenizer.load(DATA / "tokenizer.json")
    rng = np.random.default_rng(SEED)

    ids = generate(model, tok.encode(PROMPT), N_TOKENS, TEMPERATURE, TOP_K, rng)
    print(f"(model trained for {step} steps)\n")
    print(tok.decode(ids))


if __name__ == "__main__":
    main()

"""
===============================================================================
 STEP 8 of 8:  GENERATE TEXT
===============================================================================

HOW A GPT WRITES
    It only predicts ONE next token at a time, so we loop:
        1. run the model on the text so far
        2. take the scores (logits) at the LAST position
        3. pick a token: temperature, then top-k, then a random draw
        4. append it, and repeat

    temperature < 1 makes the text safer and more repetitive, > 1 wilder.
    top-k keeps only the k most likely tokens before drawing.

THE KV CACHE
    Each attention layer stores the keys and values of tokens it has already
    seen (step 5), so after the first pass we feed only the newest token.
    The model knows block_size positions; when the cache is full, we start a
    fresh one from the last half of the text.

TWO PYTORCH DETAILS
    * model.eval() turns dropout off. Without it every run would be noisier.
    * torch.no_grad() tells autograd not to record anything: we are not
      training, so this saves memory and time.

HOW TO RUN
    python step08_generate.py     (after step 7 has saved data/ckpt.pt)
===============================================================================
"""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

from step02_tokenizer import Tokenizer
from step06_model import GPT, GPTConfig

DATA = Path(__file__).parent / "data"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
PROMPT = "A list in Python is"
N_TOKENS = 200
TEMPERATURE = 0.8
TOP_K = 40
SEED = 0          # change it to get a different text


@torch.no_grad()
def generate(model, ids, n_tokens, temperature=1.0, top_k=None):
    """ids: (1, T) tensor of token ids. Returns (1, T + n_tokens)."""
    model.eval()
    T = model.cfg.block_size
    kv = None       # the cache: one dict per block
    pos = 0         # how many positions the cache holds

    for _ in range(n_tokens):
        if kv is None or pos == T:
            # Start (or restart) the cache from the recent text.
            context = ids[:, -(T // 2):]
            kv = [{} for _ in model.blocks]
            logits, _ = model(context, kv=kv)
            pos = context.size(1)
        else:
            # Only the newest token, at the next position.
            logits, _ = model(ids[:, -1:], kv=kv, pos0=pos)
            pos += 1

        logits = logits[:, -1, :] / temperature               # last position only: (1, V)
        if top_k:
            kth_best = torch.topk(logits, min(top_k, logits.size(-1))).values[:, -1:]
            logits[logits < kth_best] = float("-inf")           # probability 0 after softmax
        probs = F.softmax(logits, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1)       # a random draw: (1, 1)
        ids = torch.cat([ids, next_id], dim=1)
    return ids


def main():
    # The Windows console cannot show every character the model may produce;
    # errors="replace" prints a "?" for those instead of crashing.
    sys.stdout.reconfigure(errors="replace")
    torch.manual_seed(SEED)

    ckpt = torch.load(DATA / "ckpt.pt", map_location=DEVICE)
    model = GPT(GPTConfig(**ckpt["config"])).to(DEVICE)
    model.load_state_dict(ckpt["model"])
    tok = Tokenizer.load(DATA / "tokenizer.json")

    ids = torch.tensor([tok.encode(PROMPT)], device=DEVICE)    # shape (1, prompt length)
    out = generate(model, ids, N_TOKENS, TEMPERATURE, TOP_K)
    print(f"(model trained for {ckpt['step']} steps)\n")
    print(tok.decode(out[0].tolist()))


if __name__ == "__main__":
    main()

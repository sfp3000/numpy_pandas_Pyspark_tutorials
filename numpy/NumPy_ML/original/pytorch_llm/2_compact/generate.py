"""Step 4: generate text from data/ckpt.pt."""
import sys
from pathlib import Path

import torch

from model import GPT, GPTConfig
from tokenizer import Tokenizer

DATA = Path(__file__).parent / "data"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
PROMPT = "A list in Python is"
N_TOKENS, TEMPERATURE, TOP_K, SEED = 200, 0.8, 40, 0


def main():
    sys.stdout.reconfigure(errors="replace")  # the Windows console can't show every character
    torch.manual_seed(SEED)
    ckpt = torch.load(DATA / "ckpt.pt", map_location=DEVICE)
    model = GPT(GPTConfig(**ckpt["config"])).to(DEVICE)
    model.load_state_dict(ckpt["model"])
    tok = Tokenizer.load(DATA / "tokenizer.json")
    ids = torch.tensor([tok.encode(PROMPT)], device=DEVICE)
    out = model.generate(ids, N_TOKENS, TEMPERATURE, TOP_K)
    print(f"(model after {ckpt['step']} steps)\n{tok.decode(out[0].tolist())}")


if __name__ == "__main__":
    main()

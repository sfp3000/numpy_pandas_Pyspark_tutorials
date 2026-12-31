"""Step 2: train the tokenizer on part of data/corpus.txt, then encode all of it into train/val token files."""
from array import array
from pathlib import Path

import numpy as np

from tokenizer import Tokenizer

DATA = Path(__file__).parent / "data"
VOCAB_SIZE = 4096
TOKENIZER_SAMPLE_MB = 2  # BPE training is pure Python, so it learns from a sample only
VAL_FRACTION = 0.1


def encode_file(tok, path, chunk_lines=10_000):
    ids, lines = array("H"), []
    with path.open(encoding="utf-8") as f:
        for line in f:
            lines.append(line)
            if len(lines) == chunk_lines:
                ids.extend(tok.encode("".join(lines)))
                lines = []
    ids.extend(tok.encode("".join(lines)))
    return np.frombuffer(ids, dtype=np.uint16)


def main():
    corpus = DATA / "corpus.txt"
    with corpus.open(encoding="utf-8") as f:
        sample = f.read(TOKENIZER_SAMPLE_MB * 2**20)
    tok = Tokenizer.train(sample, VOCAB_SIZE, verbose=True)
    tok.save(DATA / "tokenizer.json")
    ids = encode_file(tok, corpus)
    n_val = int(len(ids) * VAL_FRACTION)
    np.save(DATA / "train.npy", ids[:-n_val])
    np.save(DATA / "val.npy", ids[-n_val:])
    print(f"{len(ids):,} tokens ({len(ids) - n_val:,} train, {n_val:,} val), vocab {tok.vocab_size}")


if __name__ == "__main__":
    main()

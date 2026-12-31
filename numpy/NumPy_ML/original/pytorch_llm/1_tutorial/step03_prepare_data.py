"""
===============================================================================
 STEP 3 of 8:  TURN THE CORPUS INTO TRAINING DATA
===============================================================================

WHAT THIS STEP DOES
    1. Trains the tokenizer from step 2 on a sample of data/corpus.txt.
    2. Encodes the WHOLE corpus into one long list of token ids.
    3. Splits that list in two and saves both parts:
         data/train.npy   90 %   the model learns from this
         data/val.npy     10 %   "validation": text the model never trains on.
                                 If the loss here stops improving while the
                                 training loss keeps falling, the model is
                                 memorizing instead of learning ("overfitting").

WHY uint16?
    Every token id is below 65,536, so each one fits in 2 bytes ("uint16" =
    unsigned 16-bit integer). That halves the file size compared to 4 bytes.

HOW THE MODEL READS THE DATA: get_batch()
    Language models are trained on one simple task: predict the next token.
    We cut random windows out of the long token list:

        tokens:   ... 17  892  45  2031  9  64  ...
        input x:      17  892  45  2031           (block_size tokens)
        target y:         892  45  2031  9        (the same window, shifted by one)

    At every position the model must guess y from x up to that point. One
    window of 256 tokens therefore gives 256 training examples at once.
    A "batch" is several windows stacked together, e.g. 32 x 256.

    get_batch() hands the batch to PyTorch as "tensors" (PyTorch's arrays)
    and moves them to the graphics card if there is one. Step 4 explains both.

HOW TO RUN
    python step03_prepare_data.py       (after step 1 has made corpus.txt)
    Next: read step04_pytorch_basics.py
===============================================================================
"""
from array import array
from pathlib import Path

import numpy as np
import torch

from step02_tokenizer import Tokenizer

DATA = Path(__file__).parent / "data"
VOCAB_SIZE = 4096          # 256 bytes + 3840 learned merges
TOKENIZER_SAMPLE_MB = 2    # BPE training is pure Python and slow, so learn from a sample
VAL_FRACTION = 0.1


def encode_file(tok, path, chunk_lines=10_000):
    """Encode a big text file a piece at a time, so memory stays small.

    array("H") is Python's compact list of 2-byte unsigned integers. A normal
    Python list would use about 30 bytes per number instead of 2.
    """
    ids = array("H")
    lines = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            lines.append(line)
            if len(lines) == chunk_lines:
                ids.extend(tok.encode("".join(lines)))
                lines = []
    ids.extend(tok.encode("".join(lines)))      # whatever is left at the end
    return np.frombuffer(ids, dtype=np.uint16)  # view the same bytes as a NumPy array


def get_batch(data, batch_size, block_size, device):
    """Pick `batch_size` random windows. Returns x and y, both (batch_size, block_size),
    as PyTorch tensors on `device` ("cuda" = the graphics card, or "cpu")."""
    # Random start positions. The "- 1" leaves room for the shifted target.
    starts = torch.randint(len(data) - block_size - 1, (batch_size,)).tolist()
    x = np.stack([data[s:s + block_size] for s in starts])
    y = np.stack([data[s + 1:s + block_size + 1] for s in starts])
    # int64 ("long") because PyTorch's embedding lookup wants normal integers.
    # torch.from_numpy shares memory with the NumPy array (no copy); .to(device)
    # then copies the batch to the graphics card.
    x = torch.from_numpy(x.astype(np.int64)).to(device)
    y = torch.from_numpy(y.astype(np.int64)).to(device)
    return x, y


def main():
    corpus = DATA / "corpus.txt"

    print(f"Training the tokenizer on the first {TOKENIZER_SAMPLE_MB} MB ...")
    with corpus.open(encoding="utf-8") as f:
        sample = f.read(TOKENIZER_SAMPLE_MB * 2**20)
    tok = Tokenizer.train(sample, VOCAB_SIZE, verbose=True)
    tok.save(DATA / "tokenizer.json")

    print("Encoding the whole corpus ...")
    ids = encode_file(tok, corpus)

    # The last 10 % becomes validation data.
    n_val = int(len(ids) * VAL_FRACTION)
    np.save(DATA / "train.npy", ids[:-n_val])
    np.save(DATA / "val.npy", ids[-n_val:])
    print(f"{len(ids):,} tokens: {len(ids) - n_val:,} for training, {n_val:,} for validation")


if __name__ == "__main__":
    main()

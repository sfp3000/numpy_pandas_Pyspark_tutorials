"""Byte-level byte-pair encoding (BPE) tokenizer, as in GPT-2."""
import json
import re
from collections import Counter

# Pre-split text into words, numbers, punctuation and spaces; merges never cross these boundaries.
SPLIT = re.compile(r"""'(?:s|t|re|ve|m|ll|d)| ?[^\W\d_]+| ?\d{1,3}| ?[^\s\w]+|_+|\s+(?!\S)|\s+""")


def merge(ids, pair, new_id):
    out, i = [], 0
    while i < len(ids):
        if i + 1 < len(ids) and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class Tokenizer:
    def __init__(self, merges=()):
        self.merges = {tuple(p): 256 + i for i, p in enumerate(merges)}
        self.vocab = {i: bytes([i]) for i in range(256)}
        for (a, b), i in self.merges.items():
            self.vocab[i] = self.vocab[a] + self.vocab[b]
        self.cache = {}

    @property
    def vocab_size(self):
        return len(self.vocab)

    @classmethod
    def train(cls, text, vocab_size, verbose=False):
        words = [(list(w.encode()), n) for w, n in Counter(SPLIT.findall(text)).items()]
        merges = []
        for new_id in range(256, vocab_size):
            pairs = Counter()
            for ids, n in words:
                for p in zip(ids, ids[1:]):
                    pairs[p] += n
            if not pairs:
                break
            best = max(pairs, key=pairs.get)
            merges.append(best)
            words = [(merge(ids, best, new_id), n) for ids, n in words if len(ids) > 1]
            if verbose and new_id % 256 == 0:
                print(f"merge {new_id}/{vocab_size}: pair {best} seen {pairs[best]} times")
        return cls(merges)

    def _encode_chunk(self, chunk):
        ids = list(chunk.encode())
        while len(ids) > 1:
            pair = min(zip(ids, ids[1:]), key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break
            ids = merge(ids, pair, self.merges[pair])
        return ids

    def encode(self, text):
        out = []
        for chunk in SPLIT.findall(text):
            if chunk not in self.cache:
                self.cache[chunk] = self._encode_chunk(chunk)
            out.extend(self.cache[chunk])
        return out

    def decode(self, ids):
        return b"".join(self.vocab[i] for i in ids).decode("utf-8", errors="replace")

    def save(self, path):
        path.write_text(json.dumps({"merges": [list(p) for p in self.merges]}))

    @classmethod
    def load(cls, path):
        return cls(json.loads(path.read_text())["merges"])

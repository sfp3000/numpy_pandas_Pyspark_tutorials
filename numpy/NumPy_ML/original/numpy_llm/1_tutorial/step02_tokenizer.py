"""
===============================================================================
 STEP 2 of 10:  THE TOKENIZER  (byte-pair encoding, BPE)
===============================================================================

THE PROBLEM
    A neural network only understands numbers. We need a way to turn text into
    a list of whole numbers ("token ids") and back again, without losing
    anything.

THREE OPTIONS
    1. One id per character:  "cat" -> [99, 97, 116]
         Small vocabulary, but sequences get very long, and the model has to
         learn spelling from scratch.
    2. One id per word:  "cat" -> [5012]
         Short sequences, but you need hundreds of thousands of ids, and any
         word not seen in training cannot be written at all.
    3. Byte-pair encoding (BPE), the middle road used by GPT models:
         Start from single bytes and repeatedly glue together the pair that
         appears most often. Common words become one token, rare words are
         built from a few pieces, and nothing is ever unknown.

WHAT IS A BYTE?
    Computers store text as bytes: numbers from 0 to 255. English letters take
    one byte each ("a" = 97). Other characters take 2 to 4 bytes using the
    UTF-8 code ("é" = 195, 169). Because we start from all 256 possible
    bytes, any text in any language can be encoded.

HOW BPE TRAINING WORKS (a tiny example)
    Text: "low lower lowest"
    Bytes:            l o w _ l o w e r _ l o w e s t      (_ is a space)
    Most common pair: (l, o)  -> new token 256 = "lo"
                      lo w _ lo w e r _ lo w e s t
    Most common pair: (lo, w) -> new token 257 = "low"
                      low _ low e r _ low e s t
    ... and so on, until the vocabulary has the size we want.

    The list of merges, in order, IS the tokenizer. Encoding new text means
    replaying those merges; decoding means looking up the bytes of each token.

ONE MORE DETAIL: PRE-SPLITTING
    Before counting pairs we split the text into chunks: words (with their
    leading space), numbers, punctuation and whitespace. Merges never cross a
    chunk boundary, so we never get silly tokens like "g." or "e t".
    It also makes training much faster: we count each distinct word once and
    multiply by how often it appears.

HOW TO RUN THE DEMO
    python step02_tokenizer.py
    Next step: step03_prepare_data.py
===============================================================================
"""
import json
import re
from collections import Counter

# A "regular expression" that cuts text into chunks. Read it as a list of
# alternatives separated by "|"; the first one that matches wins:
#   '(?:s|t|re|ve|m|ll|d)   English endings like 's  't  're
#    ?[^\W\d_]+              a word made of letters, with an optional space before it
#    ?\d{1,3}                1 to 3 digits (long numbers become several chunks)
#    ?[^\s\w]+               punctuation and symbols
#   _+                       underscores (common in code)
#   \s+(?!\S)                spaces, except the last one before a word
#   \s+                      any other whitespace
# Every character matches one of these, so no text is ever lost.
SPLIT = re.compile(r"""'(?:s|t|re|ve|m|ll|d)| ?[^\W\d_]+| ?\d{1,3}| ?[^\s\w]+|_+|\s+(?!\S)|\s+""")


def merge(ids, pair, new_id):
    """Replace every occurrence of `pair` in `ids` with `new_id`.

    merge([1, 2, 3, 1, 2], pair=(1, 2), new_id=99)  ->  [99, 3, 99]
    """
    out = []
    i = 0
    while i < len(ids):
        is_pair = i + 1 < len(ids) and ids[i] == pair[0] and ids[i + 1] == pair[1]
        if is_pair:
            out.append(new_id)
            i += 2          # skip both members of the pair
        else:
            out.append(ids[i])
            i += 1
    return out


class Tokenizer:
    def __init__(self, merges=()):
        # merges: list of pairs in the order they were learned.
        # self.merges maps pair -> new id. The first merge gets id 256,
        # because ids 0..255 are taken by the raw bytes.
        self.merges = {tuple(pair): 256 + i for i, pair in enumerate(merges)}

        # self.vocab maps id -> the bytes it stands for.
        self.vocab = {i: bytes([i]) for i in range(256)}
        for (a, b), new_id in self.merges.items():
            self.vocab[new_id] = self.vocab[a] + self.vocab[b]

        # Encoding the same word again and again is wasteful; remember results.
        self.cache = {}

    @property
    def vocab_size(self):
        return len(self.vocab)

    # ------------------------------------------------------------- training
    @classmethod
    def train(cls, text, vocab_size, verbose=False):
        """Learn (vocab_size - 256) merges from `text`."""

        # Count each distinct chunk once: {" the": 5120, " model": 830, ...}
        chunk_counts = Counter(SPLIT.findall(text))

        # Turn each chunk into its list of byte values, keeping its count.
        # " the" -> ([32, 116, 104, 101], 5120)
        words = [(list(chunk.encode("utf-8")), count) for chunk, count in chunk_counts.items()]

        merges = []
        for new_id in range(256, vocab_size):
            # Count every neighbouring pair, weighted by how often its word appears.
            pair_counts = Counter()
            for ids, count in words:
                for pair in zip(ids, ids[1:]):
                    pair_counts[pair] += count

            if not pair_counts:          # every word is already a single token
                break

            best = max(pair_counts, key=pair_counts.get)
            merges.append(best)

            # Apply the new merge everywhere. Words that are now a single token
            # can never take part in another merge, so we drop them (faster).
            words = [(merge(ids, best, new_id), count) for ids, count in words if len(ids) > 1]

            if verbose and new_id % 256 == 0:
                print(f"merge {new_id}/{vocab_size}: pair {best} seen {pair_counts[best]} times")

        return cls(merges)

    # ------------------------------------------------------------- encoding
    def _encode_chunk(self, chunk):
        """Turn one chunk into token ids by replaying the merges."""
        ids = list(chunk.encode("utf-8"))
        while len(ids) > 1:
            # Among all neighbouring pairs, find the one that was learned
            # EARLIEST (lowest id). Pairs never learned count as infinity.
            pair = min(zip(ids, ids[1:]), key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break                    # nothing left to merge
            ids = merge(ids, pair, self.merges[pair])
        return ids

    def encode(self, text):
        """Text -> list of token ids."""
        out = []
        for chunk in SPLIT.findall(text):
            if chunk not in self.cache:
                self.cache[chunk] = self._encode_chunk(chunk)
            out.extend(self.cache[chunk])
        return out

    def decode(self, ids):
        """List of token ids -> text."""
        raw = b"".join(self.vocab[i] for i in ids)
        # errors="replace": a generated sequence might stop in the middle of a
        # multi-byte character; show a "?" box instead of crashing.
        return raw.decode("utf-8", errors="replace")

    # ------------------------------------------------------------- save / load
    def save(self, path):
        path.write_text(json.dumps({"merges": [list(pair) for pair in self.merges]}))

    @classmethod
    def load(cls, path):
        return cls(json.loads(path.read_text())["merges"])


# --------------------------------------------------------------------- demo
if __name__ == "__main__":
    sample = ("The model reads the text. The model predicts the next token. "
              "Tokens are pieces of words, and the tokenizer learns them from the text. ") * 20

    print("Chunks after pre-splitting:", SPLIT.findall("The model's 3 tokens, here_now!")[:12])

    tok = Tokenizer.train(sample, vocab_size=256 + 40)
    print(f"\nLearned {len(tok.merges)} merges. The first ten tokens it built:")
    for pair, new_id in list(tok.merges.items())[:10]:
        print(f"  {new_id}: {tok.vocab[pair[0]]!r} + {tok.vocab[pair[1]]!r} -> {tok.vocab[new_id]!r}")

    sentence = "The tokenizer reads the model."
    ids = tok.encode(sentence)
    print(f"\n{sentence!r}")
    print(f"-> {len(sentence.encode())} bytes became {len(ids)} tokens: {ids}")
    print(f"-> pieces: {[tok.vocab[i].decode('utf-8', 'replace') for i in ids]}")
    print(f"-> decoded back: {tok.decode(ids)!r}")
    assert tok.decode(ids) == sentence

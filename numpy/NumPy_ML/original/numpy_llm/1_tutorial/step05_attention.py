"""
===============================================================================
 STEP 5 of 10:  CAUSAL SELF-ATTENTION  (the heart of the transformer)
===============================================================================

THE IDEA
    Each token's vector starts out knowing only about the token itself.
    Attention lets every token LOOK AT the earlier tokens and pull in
    information from the ones that matter. In "the cat sat because it was
    tired", the vector for "it" can pull in information from "cat".

    Every token makes three vectors from its own vector (three Linear maps):
        query  q : "what am I looking for?"
        key    k : "what do I contain?"            (used to be found)
        value  v : "what do I hand over if chosen?"

    For one token i:
        score[i, j]  = q_i . k_j / sqrt(D)       how well token j matches what i wants
        weight[i, :] = softmax(score[i, :])      turn scores into shares that add up to 1
        out_i        = sum_j weight[i, j] * v_j  a weighted average of the values

    Dividing by sqrt(D) (D = length of q and k) keeps the scores from getting
    huge when D is large; huge scores make softmax pick one token and stop
    learning.

CAUSAL = NO PEEKING
    When predicting the next token, the model must not see the future. So
    token i may only look at tokens 0..i. We enforce this with a "mask": we
    set every score[i, j] with j > i to minus infinity, and softmax turns
    those into weight 0.

        allowed (x) for T = 4:      j=0 1 2 3
                               i=0   x . . .
                               i=1   x x . .
                               i=2   x x x .
                               i=3   x x x x

MULTI-HEAD
    Instead of one attention with vectors of size C, we run H smaller ones
    ("heads") side by side, each with size D = C / H, and glue the results
    together. Different heads can learn different jobs: one might follow
    grammar, another might copy names. A final Linear ("proj") mixes the heads.

    For speed, q, k and v for all heads come from ONE Linear layer of size
    C -> 3C, which we then cut into pieces.

KV CACHE (only used when generating text, see step 10)
    When we generate one token at a time, the keys and values of earlier
    tokens never change. So we keep them in a small dict ("cache") and only
    compute q, k, v for the newest token. The mask then has to know that the
    new token sits at the END of a longer sequence; the formula below handles
    both cases.

HOW TO RUN THE DEMO
    python step05_attention.py
    Next: step06_model.py
===============================================================================
"""
import numpy as np

from step04_layers import Layer, Linear


class CausalSelfAttention(Layer):
    def __init__(self, d_model, n_head, rng, proj_std=0.02):
        super().__init__()
        assert d_model % n_head == 0, "d_model must split evenly into heads"
        self.n_head = n_head
        self.qkv = Linear(d_model, 3 * d_model, rng)        # makes q, k, v in one go
        self.proj = Linear(d_model, d_model, rng, proj_std)  # mixes the heads' outputs

    # ------------------------------------------------------------------ forward
    def forward(self, x, kv=None):
        B, T, C = x.shape
        H = self.n_head
        D = C // H                                     # size of one head

        # 1. Make q, k, v for every token:  (B, T, 3C) -> three times (B, T, C)
        q, k, v = np.split(self.qkv.forward(x), 3, axis=-1)

        # 2. Cut C into H heads of size D and move the head axis forward, so
        #    each head becomes a separate batch of matrices:
        #    (B, T, C) -> (B, T, H, D) -> (B, H, T, D)
        q = q.reshape(B, T, H, D).transpose(0, 2, 1, 3)
        k = k.reshape(B, T, H, D).transpose(0, 2, 1, 3)
        v = v.reshape(B, T, H, D).transpose(0, 2, 1, 3)

        # 3. KV cache (generation only): put the stored keys/values of earlier
        #    tokens in front of the new ones, and store the result for next time.
        if kv is not None:
            if "k" in kv:
                k = np.concatenate([kv["k"], k], axis=2)
                v = np.concatenate([kv["v"], v], axis=2)
            kv["k"], kv["v"] = k, v
        S = k.shape[2]          # number of keys: S = T in training, bigger with a cache

        # 4. Scores: every query against every key.  (B,H,T,D) @ (B,H,D,S) -> (B,H,T,S)
        scale = D ** -0.5       # = 1 / sqrt(D)
        scores = q @ k.transpose(0, 1, 3, 2) * scale

        # 5. Causal mask. The T queries are the LAST T of the S positions, so
        #    query i sits at position (S - T + i) and may see keys 0..S-T+i.
        #    np.triu(..., S - T + 1) keeps -inf only above that diagonal and
        #    puts 0 elsewhere. Adding 0 changes nothing; adding -inf blocks.
        mask = np.triu(np.full((T, S), -np.inf, dtype=scores.dtype), S - T + 1)
        scores = scores + mask

        # 6. Softmax along the keys (stable version: subtract the row max first).
        weights = np.exp(scores - scores.max(axis=-1, keepdims=True))
        weights /= weights.sum(axis=-1, keepdims=True)             # (B, H, T, S)

        # 7. Weighted average of the values.  (B,H,T,S) @ (B,H,S,D) -> (B,H,T,D)
        out = weights @ v

        # 8. Glue the heads back together: (B,H,T,D) -> (B,T,H,D) -> (B,T,C)
        out = out.transpose(0, 2, 1, 3).reshape(B, T, C)

        # Cache what backward() needs.
        self.q, self.k, self.v, self.weights = q, k, v, weights
        return self.proj.forward(out)

    # ----------------------------------------------------------------- backward
    def backward(self, dy):
        """Walk steps 8 -> 1 in reverse. (Training never uses the KV cache.)"""
        B, T, C = dy.shape
        H = self.n_head
        D = C // H
        q, k, v, weights = self.q, self.k, self.v, self.weights

        # Undo step 8 (and the output Linear): back to one matrix per head.
        d_out = self.proj.backward(dy)                              # (B, T, C)
        d_out = d_out.reshape(B, T, H, D).transpose(0, 2, 1, 3)     # (B, H, T, D)

        # Step 7: out = weights @ v. A matrix product A @ B has the gradients
        #   dA = d_out @ B^T   and   dB = A^T @ d_out.
        d_weights = d_out @ v.transpose(0, 1, 3, 2)                 # (B, H, T, T)
        dv = weights.transpose(0, 1, 3, 2) @ d_out                  # (B, H, T, D)

        # Step 6: softmax. For one row, with p = softmax(s):
        #   ds_j = p_j * (dp_j - sum_k p_k * dp_k)
        # Masked positions have p = 0, so they get zero gradient automatically.
        # Step 4's scale is folded in here too.
        d_scores = weights * (d_weights - (d_weights * weights).sum(axis=-1, keepdims=True))
        d_scores *= D ** -0.5

        # Step 4: scores = q @ k^T, same matrix-product rule as above.
        dq = d_scores @ k                                           # (B, H, T, D)
        dk = d_scores.transpose(0, 1, 3, 2) @ q                     # (B, H, T, D)

        # Undo step 2 for each of dq, dk, dv, then undo step 1 (glue them in
        # the same q|k|v order) and go back through the qkv Linear.
        def merge_heads(a):
            return a.transpose(0, 2, 1, 3).reshape(B, T, C)
        d_qkv = np.concatenate([merge_heads(dq), merge_heads(dk), merge_heads(dv)], axis=-1)
        return self.qkv.backward(d_qkv)


# --------------------------------------------------------------------- demo
if __name__ == "__main__":
    rng = np.random.default_rng(0)
    B, T, C, H = 1, 5, 8, 2
    attn = CausalSelfAttention(C, H, rng)
    # Bigger weights than the 0.02 used for training, so the pattern is easy to see.
    attn.qkv.params["W"] = (rng.standard_normal((C, 3 * C)) * 0.8).astype(np.float32)

    x = rng.standard_normal((B, T, C)).astype(np.float32)
    y = attn.forward(x)
    print(f"input {x.shape} -> output {y.shape}  (same shape: one updated vector per token)\n")
    np.set_printoptions(precision=2, suppress=True)
    print("Attention weights of head 0 (row i = token i, column j = how much it looks at token j):")
    print(attn.weights[0, 0])
    print("\nThe upper-right triangle is exactly 0 (no peeking at the future), and every row adds up to 1:")
    print(attn.weights[0, 0].sum(axis=-1))

    # The KV cache gives the same answer as running the whole sequence at once.
    cache = {}
    first = attn.forward(x[:, :3], kv=cache)           # tokens 0..2 together
    rest = [attn.forward(x[:, i:i + 1], kv=cache) for i in (3, 4)]  # then one at a time
    same = np.allclose(np.concatenate([first] + rest, axis=1), y, atol=1e-5)
    print(f"\nKV cache, one token at a time, matches the full pass: {same}")

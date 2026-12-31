numpy-gpt: a small GPT trained on your PDFs, NumPy only (manual backprop)

Pipeline
  python extract.py     PDFs in PDF_DIRS -> data/corpus.txt          (needs pymupdf)
  python prepare.py     BPE tokenizer + data/train.npy, data/val.npy
  python gradcheck.py   numerical check of every backward pass
  python train.py       trains, checkpoints to data/ckpt.npz, resumes automatically
  python generate.py    samples text with a KV cache

Modules
  tokenizer.py   byte-level BPE (GPT-2 style pre-split)
  layers.py      Layer base, Linear, Embedding, LayerNorm, GELU,
                 CausalSelfAttention, MLP, Block, cross_entropy
  model.py       GPTConfig, GPT (tied embeddings, pre-norm), checkpoint I/O
  optim.py       AdamW, global-norm clipping, warmup + cosine schedule

Defaults
  vocab 4096, context 128, 4 layers, 4 heads, d_model 256 -> 4,240,896 parameters
  batch 16 x 128 tokens, 20k steps, lr 1e-3 -> 1e-4, ~2-3 s/step on CPU

Settings are constants at the top of each script.

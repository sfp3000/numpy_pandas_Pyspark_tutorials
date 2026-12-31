torch-gpt: a small GPT trained on your PDFs, in PyTorch

Pipeline
  python extract.py     PDFs in PDF_DIRS -> data/corpus.txt          (needs pymupdf)
  python prepare.py     BPE tokenizer + data/train.npy, data/val.npy
  python train.py       trains on GPU if available, checkpoints to data/ckpt.pt, resumes
  python generate.py    samples text with a KV cache

Modules
  tokenizer.py   byte-level BPE (GPT-2 style pre-split)
  model.py       GPTConfig, GPT (pre-norm, tied embeddings, SDPA attention,
                 dropout), decay/no-decay AdamW groups, KV-cached generate()

Defaults
  vocab 4096, context 256, 6 layers, 6 heads, d_model 384, dropout 0.1
  -> 12,318,720 parameters
  batch 32 x 256 tokens, 20k steps, lr 6e-4 -> 6e-5 (warmup 500, cosine)
  ~10 s/step on CPU; for the GPU install the CUDA build of PyTorch
  (pytorch.org/get-started/locally)

Settings are constants at the top of each script.

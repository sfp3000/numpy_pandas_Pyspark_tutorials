A SMALL LANGUAGE MODEL (GPT) FROM SCRATCH IN NUMPY  -  TUTORIAL VERSION
=====================================================================

This folder builds a GPT-style language model with nothing but Python and
NumPy. Every forward pass AND every backward pass (the gradients) is written
by hand, so nothing is hidden. Only step 1 uses an extra library (PyMuPDF),
to read the PDF files.

Each file is one lesson. It starts with a long explanation, the code is
commented line by line, and most files end with a small demo you can run on
its own in a few seconds (no PDFs or training needed).

READ THEM IN THIS ORDER
-----------------------
  step01_extract_text.py   PDFs -> one clean text file (data/corpus.txt)
  step02_tokenizer.py      byte-pair encoding: text <-> token ids          [demo]
  step03_prepare_data.py   tokenize the corpus, train/validation split, batches
  step04_layers.py         Linear, Embedding, LayerNorm, GELU, loss         [demo]
  step05_attention.py      causal multi-head self-attention, KV cache       [demo]
  step06_model.py          the full GPT, residual stream, checkpoints       [demo]
  step07_gradcheck.py      proves every backward pass is correct            [demo]
  step08_optimizer.py      AdamW, gradient clipping, learning-rate schedule [demo]
  step09_train.py          the training loop
  step10_generate.py       writing text with temperature and top-k

HOW THE FILES DEPEND ON EACH OTHER
----------------------------------
  step02 <- step03 <- step09
  step04 <- step05 <- step06 <- step07, step09, step10
  step08 <- step09
  step02 <- step10

TO ACTUALLY TRAIN IT (optional)
-------------------------------
  pip install numpy pymupdf
  python step01_extract_text.py   (edit PDF_DIRS first; minutes to an hour)
  python step03_prepare_data.py   (tokenizer training on 2 MB, then encoding)
  python step07_gradcheck.py      (seconds; should print "All gradients are correct.")
  python step09_train.py          (about 2-3 s per step on the CPU; Ctrl+C any time, it resumes)
  python step10_generate.py

SIZE OF THE DEFAULT MODEL
-------------------------
  vocabulary 4,096 tokens, context 128 tokens, 4 layers, 4 heads, width 256
  4,240,896 parameters (about 16 MB as float32)

WORDS USED IN THESE LESSONS
---------------------------
  token          a piece of text (a word, part of a word, or a symbol) with an id
  vocabulary     the set of all tokens the model knows (4,096 here)
  embedding      a learned vector (list of numbers) that stands for a token or position
  logits         raw scores, one per possible next token, before softmax
  softmax        turns scores into probabilities that add up to 1
  loss           one number saying how wrong the model is; training lowers it
  gradient       how much the loss changes when one number is nudged up
  backpropagation  computing all gradients by running the chain rule backwards
  learning rate  the size of each update step
  batch          several text windows processed together
  overfitting    memorizing the training text instead of learning general patterns

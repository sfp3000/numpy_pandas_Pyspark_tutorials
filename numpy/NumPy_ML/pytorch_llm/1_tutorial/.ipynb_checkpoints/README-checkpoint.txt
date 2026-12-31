A SMALL LANGUAGE MODEL (GPT) FROM SCRATCH IN PYTORCH  -  TUTORIAL VERSION
=======================================================================

The same GPT as the NumPy course (C:\saad\claude\numpy_llm), rebuilt in
PyTorch. PyTorch computes the gradients for you ("autograd") and can run on
the graphics card, so the model here is three times bigger and trains much
faster. Attention is still written out by hand so you can see every step.

Each file is one lesson: a long explanation at the top, commented code, and
(for most files) a short demo that runs in seconds without any PDFs.

READ THEM IN THIS ORDER
-----------------------
  step01_extract_text.py    PDFs -> one clean text file (data/corpus.txt)
  step02_tokenizer.py       byte-pair encoding: text <-> token ids        [demo]
  step03_prepare_data.py    tokenize the corpus, split, make batches
  step04_pytorch_basics.py  tensors, autograd, nn.Module, GPU, dropout    [demo]
  step05_attention.py       causal multi-head self-attention, KV cache    [demo]
  step06_model.py           the full GPT                                  [demo]
  step07_train.py           AdamW, schedule, clipping, GPU, checkpoints
  step08_generate.py        writing text with temperature and top-k

  Steps 1-3 are the same as in the NumPy course (only get_batch changed).

WHAT CHANGED COMPARED WITH THE NUMPY VERSION
--------------------------------------------
  NumPy course                         PyTorch course
  hand-written backward() per layer    loss.backward() (autograd)
  step07_gradcheck.py                  not needed: autograd is already tested
  our own AdamW and clipping           torch.optim.AdamW, clip_grad_norm_
  CPU only                             GPU if available ("cuda")
  4.2 M parameters, context 128        12.3 M parameters, context 256
  no dropout                           dropout 0.1 (model.train() / model.eval())

TO ACTUALLY TRAIN IT (optional)
-------------------------------
  pip install numpy pymupdf torch
  For the GPU you need PyTorch's CUDA build: get the command from
  https://pytorch.org/get-started/locally/ (Windows, Pip, CUDA).

  python step01_extract_text.py   (edit PDF_DIRS first)
  python step03_prepare_data.py
  python step07_train.py          (Ctrl+C any time; it resumes)
  python step08_generate.py

WORDS USED IN THESE LESSONS
---------------------------
  tensor         PyTorch's array; like a NumPy array but can live on the GPU
  GPU / cuda     the graphics card; "cuda" is NVIDIA's name for computing on it
  autograd       PyTorch's automatic backward pass (chain rule)
  nn.Module      a layer or model that keeps track of its own weights
  state_dict     a dict of every weight by name, used for saving and loading
  dropout        randomly zeroing some numbers during training, to reduce memorizing
  token, logits, softmax, loss, gradient, learning rate: see the NumPy README

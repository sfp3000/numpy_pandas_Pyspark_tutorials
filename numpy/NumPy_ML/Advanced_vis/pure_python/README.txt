ADVANCED AI, VISUAL EDITION, IN PURE PYTHON: LESSONS 1-50
=========================================================
Folder: C:\saad\claude\Advanced_vis\pure_python

WHAT THIS IS
  The pure Python twins of ..\Numpy\01-05: the same file names, lessons, experiments and charts, in the same four
  steps (1. data creation, 2. visualize the data, 3. the algorithm's code, 4. visualize the results), followed by
  "What to notice" and "Try it yourself". Every step uses only plain Python (lists, loops and the standard
  library: math, random, bisect, heapq, itertools...). matplotlib only draws the charts. No NumPy, PyTorch, SciPy
  or scikit-learn anywhere.

  Open a notebook next to its NumPy twin to compare them line by line: one lesson in one file matches the same
  lesson in the other.

  Things NumPy does in one call are written out here: matrix products, Gaussian elimination (solving equations and
  inverting), Cholesky factorization, and eigen-decomposition and SVD by Jacobi rotations.

WHY ONLY LESSONS 1-50
  Lessons 51-100 (..\Numpy\06-10) train neural networks, mostly small GPT-style language models, with a
  hand-written autograd engine. Plain Python manages about 23 million multiply-adds per second on this computer.
  At that speed a single lesson (for example lesson 51, a 64-wide GPT trained for 1,200 steps) would take about
  7 hours, and each notebook a day or more. Shrinking those models enough to run would stop most of the lessons
  from showing their effect, so they stay NumPy / PyTorch only.

HOW THE NUMBERS DIFFER FROM THE NUMPY NOTEBOOKS
  The data is made with the same recipes, but with Python's random module instead of NumPy's generator, so the
  random numbers (and therefore the printed results) differ slightly. The conclusions are the same unless a note
  says otherwise. Each notebook's "What to notice" notes and "What you should see" paragraphs were checked
  against that notebook's own outputs and rewritten where needed.

SCALED DOWN TO KEEP THE RUN TIME REASONABLE (each lesson says so in a "Pure Python note")
  17  Low-rank compression (ASVD): d = 128 instead of 256 (the SVD is done by Jacobi rotations)
  21  ColBERT: looks up word-to-word similarities instead of multiplying token matrices (same results)
  27  Vamana / DiskANN: 1,000 vectors and 50 queries instead of 4,000
  28  Binary embeddings: 10,000 documents instead of 20,000 (bits packed into Python integers)
  31  XGBoost: 2,000 rows and 100 trees instead of 4,000 and 150
  34  Sparse Gaussian processes: the exact GP uses 1,000 points instead of 3,000
  44  K-FAC: the full-data loss is measured every 10 steps (training unchanged)
  46  Neural tangent kernel: width 2,000 instead of 20,000
  47  muP: widths 16/32/64 on 128 examples, 30 steps, instead of 32/128/512 on 512 examples, 200 steps
  Also, notebook 03's setup builds its word vectors with a randomized eigen-decomposition of the sparse PPMI
  matrix instead of a full SVD.

NOTEBOOKS
  01_llm_systems_and_parallelism.ipynb                    lessons 1-10    about 20 s
  02_quantization_numerics_and_tokenization.ipynb         lessons 11-20   about 1 min
  03_advanced_rag_and_retrieval.ipynb                     lessons 21-30   about 1 min
  04_probabilistic_and_causal_ml.ipynb                    lessons 31-40   about 1.5 min
  05_game_theory_optimization_and_new_attention.ipynb     lessons 41-50   about 3 min
  (measured run times on this computer)

LESSONS
  01  1 FlashAttention: the tiled forward and backward pass
      2 Tensor parallelism (Megatron-style)
      3 Pipeline parallelism: GPipe vs. 1F1B schedules
      4 ZeRO: sharding optimizer state, gradients and weights
      5 Ring attention: one sequence across many devices
      6 KV-cache eviction: heavy hitters (H2O) vs. a sliding window
      7 KV-cache quantization (KIVI)
      8 Tree speculative decoding
      9 Jacobi decoding: guessing many tokens at once
     10 Scaling laws and compute-optimal training (Chinchilla)
  02 11 Floating-point formats: FP32 to FP8, and stochastic rounding
     12 Microscaling: MXFP4 and NVFP4
     13 NF4: the 4-bit "normal float" of QLoRA
     14 SmoothQuant: moving outliers from activations to weights
     15 AWQ: activation-aware weight quantization
     16 Hadamard rotations (QuaRot): spreading outliers out
     17 Activation-aware low-rank compression (ASVD)
     18 Watermarking LLM text
     19 The Unigram tokenizer (SentencePiece)
     20 Entropy-based byte patching (Byte Latent Transformer)
  03 21 ColBERT: late interaction (MaxSim)
     22 Query expansion with pseudo-relevance feedback (RM3)
     23 GraphRAG: entity graphs and communities (Louvain)
     24 RAPTOR: a tree of summaries
     25 Chunking strategies: fixed, sentence and semantic
     26 Contextual retrieval: give every chunk its context
     27 Vamana / DiskANN: a graph index for disk
     28 Binary and int8 embeddings with rescoring
     29 Evaluating RAG: nDCG, MRR and faithfulness
     30 Agentic multi-hop RAG with a memory write path
  04 31 XGBoost from scratch: second-order boosting
     32 Variational inference: Bayesian logistic regression
     33 Hamiltonian Monte Carlo
     34 Sparse Gaussian processes (inducing points)
     35 Bayesian optimization
     36 Kalman filter and particle filter
     37 Causal effects from observational data: IPW and doubly robust
     38 Causal discovery: the PC algorithm
     39 Optimal transport and the Sinkhorn algorithm
     40 Survival analysis: Kaplan-Meier and Cox regression
  05 41 Counterfactual regret minimization: solving poker
     42 Maximum-entropy inverse RL: learning the reward from an expert
     43 Successor representation: instant re-planning
     44 Natural gradient and K-FAC
     45 Shampoo: matrix preconditioning
     46 The neural tangent kernel: very wide networks are kernel machines
     47 muP: tune a small model, transfer to a big one
     48 Deep equilibrium models and implicit differentiation
     49 Gated DeltaNet: linear attention with a delta-rule memory
     50 DeepSeek Sparse Attention: a lightning indexer picks the keys

KNOWN QUIRK
  Lesson 23 (GraphRAG) builds entities from Python sets of strings, which Python orders differently in every
  session, so the communities it finds change from run to run (as in the NumPy and PyTorch versions).

HOW TO RUN
  Open a notebook in Jupyter and use Run All. Needs only Python and matplotlib (C:\Python311 has both).
  The notebooks have been run once, so you can read the outputs without running anything.

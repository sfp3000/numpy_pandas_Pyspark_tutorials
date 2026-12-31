ADVANCED AI, VISUAL EDITION: 100 LESSONS IN 4 STEPS EACH, IN BOTH NUMPY AND PYTORCH
====================================================================================
Folder: C:\saad\claude\Advanced_vis
  Numpy\     all 100 lessons in NumPy (10 notebooks, 01-10)
  pytorch\   the same 100 lessons in PyTorch (10 notebooks, 01-10)
  pure_python\  lessons 1-50 in plain Python, no libraries but matplotlib (notebooks 01-05; see its README.txt
             for why 51-100 are not included)

  The two folders hold twins: a notebook has the SAME FILE NAME in both folders and the same lessons, data,
  experiments and charts. Only step 3 (the algorithm's code) differs, so you can open the two side by side and
  compare NumPy with PyTorch line by line.

WHAT THIS IS
  The same 100 lessons as ..\Advanced, rewritten so that every lesson follows the same four steps:
    1. Data creation          make (or load) the example data
    2. Visualize the data     look at it before any learning happens
    3. The algorithm's code   the method itself, in NumPy or PyTorch, with printed results
    4. Visualize the results  charts of what the method did, with a "What you should see" guide
  followed by "What to notice" and two "Try it yourself" exercises. Each step is one code cell, so charts
  appear in one piece. The experiments and numbers match ..\Advanced (same seeds and settings), with extra
  logging added only to draw the charts.

  About the lessons themselves: the third set of lessons, after ..\ml_examples_numpy (about 200 classic lessons) and ..\new (100 lessons on
  2018-2025 methods). Nothing here repeats either set. The focus is advanced and recent work, including
  2025-2026 developments: hybrid linear attention (Gated DeltaNet, as in Qwen3-Next and Kimi Linear),
  DeepSeek Sparse Attention, DeepSeek's mHC hyper-connections, gated attention, DAPO / Dr. GRPO / GSPO,
  on-policy distillation, Tiny Recursive Models, MeanFlow, diffusion language models, agentic RAG with memory,
  Titans, BitNet b1.58, and a tool-using agent trained with RL.

  Every lesson has a plain-language explanation, a Type / Library / Level label, runnable code with a small
  experiment, charts, and "What to notice" notes written to match the actual printed results. Where a method does
  not win at this tiny scale, or a first attempt failed while the lesson was being built, the notes say so
  and explain why.

  All data is synthetic or ships with Python. Nothing is downloaded. The notebooks have been run once, so
  you can read the outputs without running anything.

HOW THE TWINS WERE MADE
  Lessons 1-50 were first written in NumPy; their PyTorch twins (pytorch\01-05) rewrite step 3 in PyTorch in
  float64 with the same NumPy random data, so the printed numbers mostly match exactly (37 of 50 lessons are
  identical; the rest differ only in rounding or in how ties are broken).
  Lessons 51-100 were first written in PyTorch; their NumPy twins (Numpy\06-10) cannot use PyTorch's automatic
  gradients, so each one's setup cell contains a small hand-written autograd engine: a Tensor class that records
  every operation and runs the chain rule backwards, plus Linear, LayerNorm, attention, LSTM/GRU, convolution,
  CTC loss, Adam/AdamW and so on, with the same names as PyTorch so the two versions read alike. NumPy draws
  different random starting weights than PyTorch, so in these five notebooks the printed numbers differ, and
  sometimes a result changes (for example lesson 54, STaR, does not take off in the NumPy run). Each notebook's
  "What to notice" notes describe the numbers THAT notebook prints, and say so where the two disagree.

  Known quirks:
  - Lesson 23 (GraphRAG, in both 03 notebooks) builds entities from Python sets of strings. Python orders such
    sets differently in every session, so the communities it finds change from run to run.
  - The PyTorch installed in C:\Python311 (2.4.0, CPU) gives wrong sums from index_add_ / scatter_add_ /
    scatter_reduce with int64 indices on wide rows. The new PyTorch twins (pytorch\01-05) avoid those functions.
    pytorch\08 lesson 79 (kNN-LM) uses scatter_add_; its results agree closely with the NumPy twin, so it
    looks unaffected, but keep this in mind if you change it.

HOW TO RUN
  Open a notebook in Jupyter and use Run All. Everything runs on the CPU. Needs numpy (below 2), torch and
  matplotlib, which your Jupyter Python (C:\Python311) already has. Run times on this computer:
      notebook   NumPy     PyTorch
      01-05      1-3 min   under 4 min each
      06         21 min    8 min
      07         50 min    15 min
      08         31 min    12 min
      09         29 min    9 min
      10         19 min    6 min
  The NumPy 06-10 notebooks are slower because their hand-written autograd runs in plain Python and NumPy.
  The notebooks can be read in any order; within each one, lessons go from easier to harder.
  Prerequisites are named at the top of each notebook (usually lessons in ..\new).

LABELS
  Type      how the model learns (supervised, unsupervised, self-supervised, reinforcement, preference
            learning, imitation, causal inference...) or what kind of lesson it is (building block = a part
            of a network; training technique = works with any learning type; no training = an algorithm you
            run, such as search, decoding, compression or a systems trick).
  Library   NumPy and PyTorch (one twin in each folder).
  Level     1 (easy) to 5 (hard).

FULL INDEX  (number, lesson, type, level; every notebook is in both folders)

01_llm_systems_and_parallelism.ipynb  (LLM Systems and Parallelism)   in Numpy\ and pytorch\
    1. FlashAttention: the tiled forward and backward pass                No training (systems)                      4
    2. Tensor parallelism (Megatron-style)                                No training (systems)                      3
    3. Pipeline parallelism: GPipe vs. 1F1B schedules                     No training (systems)                      3
    4. ZeRO: sharding optimizer state, gradients and weights              No training (systems)                      3
    5. Ring attention: one sequence across many devices                   No training (systems)                      4
    6. KV-cache eviction: heavy hitters (H2O) vs. a sliding window        No training (systems)                      3
    7. KV-cache quantization (KIVI)                                       No training (compression)                  3
    8. Tree speculative decoding                                          No training (inference)                    4
    9. Jacobi decoding: guessing many tokens at once                      No training (inference)                    4
   10. Scaling laws and compute-optimal training (Chinchilla)             Supervised (curve fitting)                 3

02_quantization_numerics_and_tokenization.ipynb  (Number Formats, Quantization and Tokenization)   in Numpy\ and pytorch\
   11. Floating-point formats: FP32 to FP8, and stochastic rounding       No training (numerics)                     2
   12. Microscaling: MXFP4 and NVFP4                                      No training (compression)                  3
   13. NF4: the 4-bit "normal float" of QLoRA                             No training (compression)                  3
   14. SmoothQuant: moving outliers from activations to weights           No training (compression)                  3
   15. AWQ: activation-aware weight quantization                          No training (compression)                  3
   16. Hadamard rotations (QuaRot): spreading outliers out                No training (compression)                  4
   17. Activation-aware low-rank compression (ASVD)                       No training (compression)                  3
   18. Watermarking LLM text                                              No training                                3
   19. The Unigram tokenizer (SentencePiece)                              Unsupervised                               4
   20. Entropy-based byte patching (Byte Latent Transformer)              Unsupervised                               3

03_advanced_rag_and_retrieval.ipynb  (Advanced RAG and Retrieval)   in Numpy\ and pytorch\
   21. ColBERT: late interaction (MaxSim)                                 No training                                3
   22. Query expansion with pseudo-relevance feedback (RM3)               No training                                2
   23. GraphRAG: entity graphs and communities (Louvain)                  Unsupervised                               4
   24. RAPTOR: a tree of summaries                                        Unsupervised                               3
   25. Chunking strategies: fixed, sentence and semantic                  No training                                2
   26. Contextual retrieval: give every chunk its context                 No training                                2
   27. Vamana / DiskANN: a graph index for disk                           No training                                4
   28. Binary and int8 embeddings with rescoring                          No training (compression)                  2
   29. Evaluating RAG: nDCG, MRR and faithfulness                         No training (evaluation)                   2
   30. Agentic multi-hop RAG with a memory write path                     No training                                3

04_probabilistic_and_causal_ml.ipynb  (Probabilistic, Causal and Tabular ML)   in Numpy\ and pytorch\
   31. XGBoost from scratch: second-order boosting                        Supervised                                 4
   32. Variational inference: Bayesian logistic regression                Supervised (Bayesian)                      4
   33. Hamiltonian Monte Carlo                                            Supervised (Bayesian)                      4
   34. Sparse Gaussian processes (inducing points)                        Supervised (Bayesian)                      4
   35. Bayesian optimization                                              No training (black-box search)             3
   36. Kalman filter and particle filter                                  Unsupervised (state estimation)            3
   37. Causal effects from observational data: IPW and doubly robust      Causal inference                           3
   38. Causal discovery: the PC algorithm                                 Causal inference                           4
   39. Optimal transport and the Sinkhorn algorithm                       No training                                3
   40. Survival analysis: Kaplan-Meier and Cox regression                 Supervised                                 3

05_game_theory_optimization_and_new_attention.ipynb  (Game Theory, Optimization Theory and New Attention Designs)   in Numpy\ and pytorch\
   41. Counterfactual regret minimization: solving poker                  Reinforcement (self-play)                  4
   42. Maximum-entropy inverse RL: learning the reward from an expert     Imitation (inverse RL)                     4
   43. Successor representation: instant re-planning                      Reinforcement                              3
   44. Natural gradient and K-FAC                                         Training technique                         4
   45. Shampoo: matrix preconditioning                                    Training technique                         4
   46. The neural tangent kernel: very wide networks are kernel machines  Theory (supervised)                        4
   47. muP: tune a small model, transfer to a big one                     Training technique                         4
   48. Deep equilibrium models and implicit differentiation               Building block                             4
   49. Gated DeltaNet: linear attention with a delta-rule memory          Building block                             4
   50. DeepSeek Sparse Attention: a lightning indexer picks the keys      Building block                             4

06_reasoning_and_post_training.ipynb  (Reasoning and Post-Training, 2024-2026)   in Numpy\ and pytorch\
   51. Chain-of-thought training: a scratchpad for arithmetic             Supervised                                 3
   52. Process vs. outcome verification                                   No training (verification)                 4
   53. Test-time scaling: voting and verifier-guided best-of-N            No training (inference)                    3
   54. STaR: a model that teaches itself to reason                        Self-supervised (self-training)            4
   55. DAPO: clip-higher, dynamic sampling, token-level loss              Reinforcement                              5
   56. Dr. GRPO and GSPO: fixing GRPO's biases                            Reinforcement                              5
   57. KTO: learning from thumbs up and thumbs down                       Preference learning                        4
   58. On-policy distillation                                             Supervised (distillation)                  4
   59. Reward hacking: when the reward model is wrong                     Reinforcement                              4
   60. Tool use: a model that learns to call a calculator                 Supervised                                 4

07_new_architectures.ipynb  (New Architectures, 2024-2026)   in Numpy\ and pytorch\
   61. Gated attention: an output gate that removes attention sinks       Building block                             4
   62. Hyper-connections and mHC (DeepSeek, 2026)                         Building block                             5
   63. A Gated DeltaNet hybrid (3 linear layers : 1 attention layer)      Building block                             5
   64. Titans: a memory that learns at test time                          Building block                             5
   65. Tiny Recursive Model: reasoning by recursion (2025)                Supervised                                 4
   66. xLSTM: the mLSTM matrix memory                                     Building block                             4
   67. Cross-layer KV sharing                                             Building block                             4
   68. LayerSkip: early exit and self-speculative decoding                Training technique                         4
   69. BitNet b1.58: ternary weights                                      Training technique                         4
   70. Quantization-aware training vs. post-training quantization         Training technique                         3

08_efficient_training_and_data.ipynb  (Efficient Training, Data and Model Surgery)   in Numpy\ and pytorch\
   71. GaLore: full training with low-rank optimizer memory               Training technique                         4
   72. PiSSA and LoRA+: better-initialized, better-tuned LoRA             Supervised (fine-tuning)                   4
   73. Schedule-free AdamW                                                Training technique                         3
   74. Sequence packing with document masks                               Training technique                         3
   75. DoReMi: learning the data mixture                                  Training technique                         4
   76. Model collapse: training on your own output                        Self-supervised                            3
   77. Machine unlearning and membership inference                        Supervised                                 4
   78. ROME: editing one fact inside a model                              Interpretability (model editing)           5
   79. kNN-LM: a language model with a lookup table                       Self-supervised + retrieval                3
   80. Masked diffusion language models (LLaDA-style)                     Self-supervised (generative)               5

09_generative_and_multimodal.ipynb  (Generative and Multimodal Models)   in Numpy\ and pytorch\
   81. Consistency distillation: one-step generation                      Unsupervised (generative)                  5
   82. MeanFlow: learning average velocities (2025)                       Unsupervised (generative)                  5
   83. Reflow: straightening flow paths                                   Unsupervised (generative)                  4
   84. VAR: next-scale prediction for images                              Unsupervised (generative)                  5
   85. Residual vector quantization: a neural audio codec                 Unsupervised (compression)                 4
   86. CTC: speech recognition without alignments                         Supervised                                 4
   87. A LLaVA-style vision-language model                                Supervised (multimodal)                    5
   88. I-JEPA: predicting in embedding space                              Self-supervised                            4
   89. DINO: self-distillation without labels                             Self-supervised                            4
   90. 2D Gaussian splatting                                              No training (optimization fit)             4

10_science_robotics_and_agents.ipynb  (Science, Robotics and Agents)   in Numpy\ and pytorch\
   91. Hash-grid neural fields (Instant-NGP)                              Supervised (fitting)                       4
   92. Diffusion policy vs. behavior cloning                              Imitation (supervised)                     4
   93. E(n)-equivariant graph networks                                    Supervised                                 4
   94. Neural ODEs: learning continuous dynamics                          Supervised                                 4
   95. Hamiltonian neural networks: physics that conserves energy         Supervised                                 4
   96. Fourier neural operators: solving PDEs at any resolution           Supervised                                 4
   97. SINDy: discovering equations from data                             Supervised (sparse regression)             3
   98. TabPFN-style in-context learning for tables                        Supervised (meta-learning)                 5
   99. Semantic entropy: detecting when a model is making things up       No training (uncertainty)                  3
  100. Capstone: a tool-using agent trained with RL                       Reinforcement                              5

LESSONS BY TYPE
  no training             31   lessons 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15, 16, 17, 18, 21, 22, 25, 26, 27, 28, 29, 30, 35, 39, 52, 53, 90, 99
  supervised              21   lessons 10, 31, 32, 33, 34, 40, 46, 51, 58, 60, 65, 72, 77, 86, 87, 91, 93, 94, 95, 96, 97
  unsupervised            10   lessons 19, 20, 23, 24, 36, 81, 82, 83, 84, 85
  training technique      10   lessons 44, 45, 47, 68, 69, 70, 71, 73, 74, 75
  building block           9   lessons 48, 49, 50, 61, 62, 63, 64, 66, 67
  reinforcement            6   lessons 41, 43, 55, 56, 59, 100
  self-supervised          6   lessons 54, 76, 79, 80, 88, 89
  causal inference         2   lessons 37, 38
  imitation learning       2   lessons 42, 92
  preference learning      1   lessons 57
  interpretability         1   lessons 78
  meta-learning            1   lessons 98

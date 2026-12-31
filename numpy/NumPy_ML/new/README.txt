AI LESSONS: 100 NEWER ALGORITHMS IN 11 JUPYTER NOTEBOOKS
=========================================================
Folder: C:\saad\claude\new

WHAT THIS IS
  100 lessons, ordered from easy to hard, that do not repeat anything in the other lesson folders:
    ..\ml_examples_numpy (A-I notebooks)   classic ML, deep-learning basics, classic RL, transformer basics
    ..\ml_examples                          the same topics with scikit-learn / PyTorch
    ..\numpy_llm, ..\pytorch_llm            a GPT built from scratch
  This folder covers what came after: mostly methods from 2018-2025 (RAG, DPO, GRPO, Mamba, flow matching,
  DiT, MLA, sparse autoencoders, AlphaZero...).

  Every lesson has:
    - a plain-language explanation (technical words are defined where they first appear),
    - labels: Type, Library, Level (see below),
    - code you can run, with a small experiment,
    - "What to notice": what the printed numbers and plots show. These were written to match the actual
      results, including the cases where a method does NOT win at this tiny scale.

  All data is synthetic or ships with Python (Python's own source code and help text). Nothing is downloaded.
  The notebooks have already been run once, so you can read the outputs without running anything.

HOW TO RUN
  Open a notebook in Jupyter and use Run All. Each runs on the CPU; total for all 11: about 28 minutes.
  Start with 01 (it teaches the PyTorch habits the others use). After that the notebooks can be read in any
  order, but the numbers go roughly from easier to harder.
  Needs: numpy (below 2), torch, matplotlib. Your Jupyter Python (C:\Python311) already has them.
  No GPU needed: the models are tiny on purpose.

NOTEBOOKS
  01_pytorch_essentials_and_training_tricks.ipynb
      PyTorch Essentials and Modern Training Tricks (about 1 min)
  02_search_retrieval_and_rag.ipynb
      Search, Retrieval and RAG (about 1 min)
  03_trustworthy_ml.ipynb
      Trustworthy ML (about 1 min)
  04_self_and_semi_supervised.ipynb
      Self-Supervised and Semi-Supervised Learning (about 2 min)
  05_modern_transformer_architecture.ipynb
      Modern Transformer Architecture (about 4 min)
  06_llm_inference_and_decoding.ipynb
      LLM Inference and Decoding (about 1 min)
  07_sequences_graphs_and_scientific_ml.ipynb
      Time Series, State-Space Models, Graphs and Scientific ML (about 4 min)
  08_generative_models.ipynb
      Generative Models (about 4 min)
  09_finetuning_and_alignment.ipynb
      Fine-Tuning, Alignment and Compression (about 4 min)
  10_interpretability_and_emergence.ipynb
      Interpretability and Emergent Behavior (about 3 min)
  11_deep_reinforcement_learning.ipynb
      Deep Reinforcement Learning (about 2 min)

LABELS
  Type   how the model learns:
           Supervised         learns from examples that have the right answer attached
           Unsupervised       finds structure in data with no answers (includes generative models)
           Self-supervised    makes its own answers from the data (hide a word and guess it, match two views)
           Semi-supervised    a few answers plus lots of unlabeled data
           Reinforcement      learns by trial and error from rewards
           Preference learning  learns from "A is better than B" judgments
           Imitation          copies an expert's actions
           Meta-learning      learns across many small tasks so new tasks are learned fast
           Training technique a trick that works with any of the above (optimizers, precision, norms)
           Building block     a part of a network (a kind of attention, normalization, layer)
           Explainability / interpretability   explains or inspects a trained model
           No training        an algorithm you run; nothing is learned (search, decoding, compression)
  Library  NumPy, PyTorch, or Both (the same idea written in each, side by side)
  Level    1 (easy) to 5 (hard)

FULL INDEX  (number, lesson, type, library, level)

01_pytorch_essentials_and_training_tricks.ipynb
    1. Tensors and autograd vs. NumPy                                   Supervised                                   Both     1
    2. nn.Module, Dataset and DataLoader                                Supervised                                   PyTorch  1
    3. Transfer learning (reuse a trained network)                      Supervised                                   PyTorch  2
    4. Mixed precision and gradient accumulation                        Training technique                           PyTorch  2
    5. Gradient checkpointing                                           Training technique                           PyTorch  2
    6. EMA: an exponential moving average of the weights                Training technique                           PyTorch  2
    7. Lion optimizer (2023)                                            Training technique                           Both     2
    8. Muon optimizer (2024)                                            Training technique                           PyTorch  3

02_search_retrieval_and_rag.ipynb
    9. BM25 keyword search                                              No training                                  NumPy    1
   10. Hybrid search: reciprocal rank fusion and MMR                    No training                                  NumPy    1
   11. Locality-sensitive hashing (LSH)                                 No training                                  NumPy    2
   12. IVF-PQ: compressed vector search                                 Unsupervised                                 NumPy    3
   13. HNSW graph search                                                No training                                  NumPy    3
   14. Two-tower retrieval model (recommendations)                      Supervised                                   PyTorch  3
   15. Cross-encoder reranker                                           Supervised                                   PyTorch  3
   16. A complete RAG pipeline                                          No training                                  NumPy    2

03_trustworthy_ml.ipynb
   17. Conformal prediction: guaranteed error bars                      Supervised (add-on)                          NumPy    2
   18. MC dropout: uncertainty from dropout                             Supervised                                   PyTorch  2
   19. Deep ensembles                                                   Supervised                                   PyTorch  2
   20. Adversarial examples (FGSM, PGD) and adversarial training        Supervised                                   PyTorch  3
   21. Saliency maps and integrated gradients                           Explainability                               PyTorch  2
   22. Kernel SHAP: Shapley-value explanations                          Explainability                               NumPy    3
   23. Differentially private training (DP-SGD)                         Supervised                                   PyTorch  3
   24. Federated learning (FedAvg)                                      Supervised                                   PyTorch  2
   25. Continual learning: forgetting and EWC                           Supervised                                   PyTorch  3

04_self_and_semi_supervised.ipynb
   26. SimCLR: contrastive learning from augmentations                  Self-supervised                              PyTorch  3
   27. Masked autoencoder (MAE)                                         Self-supervised                              PyTorch  3
   28. ELECTRA: spot the replaced word                                  Self-supervised                              PyTorch  3
   29. FixMatch: pseudo-labels with consistency                         Semi-supervised                              PyTorch  3
   30. CLIP: matching images and text                                   Self-supervised                              PyTorch  3
   31. Sentence embeddings with in-batch negatives                      Self-supervised                              PyTorch  3
   32. Matryoshka embeddings                                            Self-supervised                              PyTorch  3
   33. MAML: learning to learn quickly                                  Meta-learning                                PyTorch  4

05_modern_transformer_architecture.ipynb
   34. RMSNorm                                                          Building block                               Both     2
   35. SwiGLU feed-forward                                              Building block                               Both     2
   36. ALiBi: position by distance penalty                              Building block                               Both     3
   37. QK-Norm: stopping attention logits from exploding                Training technique                           PyTorch  3
   38. Pre-norm vs. post-norm                                           Training technique                           PyTorch  3
   39. RoPE scaling for longer context (PI and NTK)                     Building block                               Both     4
   40. Multi-head latent attention (MLA, DeepSeek)                      Building block                               PyTorch  4
   41. Differential attention                                           Building block                               PyTorch  4
   42. Mixture of Depths                                                Building block                               PyTorch  4
   43. DeepSeekMoE: shared and routed experts                           Building block                               PyTorch  4

06_llm_inference_and_decoding.ipynb
   44. Beam search                                                      No training                                  NumPy    2
   45. Repetition penalty and min-p sampling                            No training                                  NumPy    2
   46. Constrained decoding (guaranteed valid JSON)                     No training                                  NumPy    3
   47. Self-consistency: majority vote over samples                     No training                                  NumPy    2
   48. Speculative decoding                                             No training                                  NumPy    4
   49. Multi-token prediction heads                                     Self-supervised                              PyTorch  4
   50. Paged KV cache and continuous batching                           No training (systems)                        NumPy    3
   51. GPTQ: smarter 4-bit quantization                                 No training (compression)                    NumPy    4

07_sequences_graphs_and_scientific_ml.ipynb
   52. TCN: dilated causal convolutions (WaveNet)                       Supervised                                   PyTorch  3
   53. PatchTST: a transformer on patches of a series                   Supervised                                   PyTorch  3
   54. Chronos-style forecasting: a language model on number tokens     Self-supervised                              PyTorch  4
   55. Linear state-space models: a recurrence that is also a convolution Building block                               Both     4
   56. Mamba: the selective state-space model                           Supervised                                   PyTorch  4
   57. RetNet retention: train in parallel, run as an RNN               Building block                               Both     4
   58. Graph attention network (GAT)                                    Semi-supervised                              PyTorch  3
   59. GraphSAGE and link prediction                                    Self-supervised                              PyTorch  3
   60. Kolmogorov-Arnold networks (KAN)                                 Supervised                                   PyTorch  3
   61. Physics-informed neural network (PINN)                           No labels (physics loss)                     PyTorch  3

08_generative_models.ipynb
   62. Normalizing flow (RealNVP)                                       Unsupervised (generative)                    PyTorch  4
   63. VQ-VAE: images as a grid of discrete codes                       Unsupervised (generative)                    PyTorch  4
   64. Score matching and Langevin sampling                             Unsupervised (generative)                    PyTorch  4
   65. DDPM vs. DDIM: diffusion in 1000 steps or 20                     Unsupervised (generative)                    PyTorch  4
   66. Classifier-free guidance                                         Unsupervised (conditional generation)        PyTorch  4
   67. Flow matching (rectified flow)                                   Unsupervised (generative)                    PyTorch  4
   68. Latent diffusion                                                 Unsupervised (generative)                    PyTorch  5
   69. Diffusion transformer (DiT)                                      Unsupervised (generative)                    PyTorch  5
   70. MaskGIT: generating image tokens in parallel                     Unsupervised (generative)                    PyTorch  4

09_finetuning_and_alignment.ipynb
   71. Supervised fine-tuning (SFT) with loss masking                   Supervised                                   PyTorch  3
   72. Prompt tuning: steering a frozen model with learned vectors      Supervised                                   PyTorch  3
   73. QLoRA: LoRA on top of a 4-bit model                              Supervised                                   PyTorch  4
   74. DoRA: weight-decomposed LoRA                                     Supervised                                   PyTorch  4
   75. Reward model (Bradley-Terry)                                     Preference learning                          PyTorch  3
   76. DPO: direct preference optimization                              Preference learning                          PyTorch  4
   77. SimPO: preference optimization without a reference model         Preference learning                          PyTorch  4
   78. RLHF with PPO                                                    Reinforcement                                PyTorch  5
   79. GRPO: RL with verifiable rewards (DeepSeek-R1)                   Reinforcement                                PyTorch  5
   80. Model merging: task arithmetic and TIES                          No training                                  PyTorch  3
   81. Pruning                                                          No training (compression)                    PyTorch  3

10_interpretability_and_emergence.ipynb
   82. Linear probes: what does a layer know?                           Supervised (on activations)                  PyTorch  2
   83. The logit lens                                                   Interpretability                             PyTorch  3
   84. Activation patching: where is the information?                   Interpretability                             PyTorch  4
   85. Sparse autoencoders: untangling features                         Unsupervised                                 PyTorch  4
   86. Steering vectors                                                 Interpretability (no training)               PyTorch  4
   87. Induction heads                                                  Self-supervised (emergent)                   PyTorch  4
   88. In-context learning of linear regression                         Self-supervised (meta-learning)              PyTorch  5
   89. Grokking: sudden generalization                                  Supervised                                   PyTorch  4

11_deep_reinforcement_learning.ipynb
   90. Behavior cloning and DAgger                                      Imitation (supervised from demonstrations)   PyTorch  2
   91. A2C with generalized advantage estimation (GAE)                  Reinforcement                                PyTorch  3
   92. Double DQN and dueling networks                                  Reinforcement                                PyTorch  3
   93. Prioritized experience replay                                    Reinforcement                                NumPy    3
   94. Curiosity: random network distillation (RND)                     Reinforcement                                PyTorch  3
   95. Model-based RL: a learned model plus planning (MPC)              Reinforcement (model-based)                  PyTorch  3
   96. Offline RL: conservative Q-learning (CQL)                        Reinforcement (offline)                      PyTorch  4
   97. TD3: continuous control                                          Reinforcement                                PyTorch  4
   98. SAC: soft actor-critic                                           Reinforcement                                PyTorch  4
   99. Decision Transformer: RL as sequence prediction                  Supervised (on logged trajectories)          PyTorch  4
  100. AlphaZero: self-play with tree search                            Reinforcement (self-play)                    PyTorch  5

COUNT BY TYPE
  supervised                            23
  no training                           14
  unsupervised                          11
  self-supervised                       11
  reinforcement                         11
  building block                        10
  training technique                     7
  explainability / interpretability      5
  preference learning                    3
  semi-supervised                        2
  meta-learning                          1
  no labels (physics loss)               1
  imitation learning                     1

LESSONS BY TYPE
  supervised                           lessons 1, 2, 3, 14, 15, 17, 18, 19, 20, 23, 24, 25, 52, 53, 56, 60, 71, 72, 73, 74, 82, 89, 99
  no training                          lessons 9, 10, 11, 13, 16, 44, 45, 46, 47, 48, 50, 51, 80, 81
  unsupervised                         lessons 12, 62, 63, 64, 65, 66, 67, 68, 69, 70, 85
  self-supervised                      lessons 26, 27, 28, 30, 31, 32, 49, 54, 59, 87, 88
  reinforcement                        lessons 78, 79, 91, 92, 93, 94, 95, 96, 97, 98, 100
  building block                       lessons 34, 35, 36, 39, 40, 41, 42, 43, 55, 57
  training technique                   lessons 4, 5, 6, 7, 8, 37, 38
  explainability / interpretability    lessons 21, 22, 83, 84, 86
  preference learning                  lessons 75, 76, 77
  semi-supervised                      lessons 29, 58
  meta-learning                        lessons 33
  no labels (physics loss)             lessons 61
  imitation learning                   lessons 90

COUNT BY LIBRARY
  PyTorch     76
  NumPy       16
  Both         8


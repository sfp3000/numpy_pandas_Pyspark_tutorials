ml_examples_pytorch - PyTorch versions of the NumPy lesson notebooks D to I
=========================================================================

Each notebook here is the twin of the notebook with the same name in ..\ml_examples_numpy.

What changed and what did not
-----------------------------
- Steps 1, 2 and 4 of every lesson (make the data, chart the data, chart the results) are
  unchanged, so you can put the two versions side by side.
- Only step 3, the algorithm, is rewritten in PyTorch:
  - tensors instead of NumPy arrays
  - autograd (PyTorch computes gradients for you) instead of hand-derived gradient formulas
  - torch.optim optimizers (SGD, Adam, AdamW, RMSprop, LBFGS) and learning-rate schedulers
  - torch.nn layers where they do the same math (nn.LSTM, nn.MultiheadAttention, nn.LayerNorm,
    nn.Embedding, F.scaled_dot_product_attention, F.cross_entropy, ...)
- Random starting values still come from NumPy's seeded generator, and the math runs in
  64-bit floats like NumPy's, so most printed numbers are identical to the NumPy version.
- At the end of step 3, results are turned back into NumPy arrays so the unchanged chart
  code in step 4 works.

Needs: torch (installed for C:\Python311: torch 2.4 CPU), numpy, matplotlib.

Notebooks
---------
D_machineLearningSupervised.ipynb    37 lessons   36 print exactly the NumPy output
E_machineLearningUnsupervised.ipynb  31 lessons   29 identical
F_deeplearning.ipynb                 31 lessons   26 identical
G_ReinforcementLearning.ipynb        28 lessons   21 identical
H-foundations.ipynb                  29 lessons   22 identical
I_transformers.ipynb                 40 lessons   25 identical; runs in about 5 minutes (NumPy: 20)

In I, lessons 22-33 no longer carry their own hand-written autograd class: one short block of
PyTorch pieces (embeddings, attention, block, cross-entropy, Adam) replaces it in each lesson.

Why some numbers differ
-----------------------
Where a lesson prints different numbers, its "What to notice" notes were updated to the new
numbers, and they say why. The reasons are:
- Long or chaotic training: PyTorch adds numbers in a slightly different order than NumPy, so
  results differ in the last decimal place, and over thousands of steps (or a noisy RL run)
  those tiny differences grow. Examples: D 35 (AdaBoost near-tie), E 21 (t-SNE),
  F 7, 8, 9, 12, G 21 (REINFORCE), H 6, 9 (SMO), 10 (simulated annealing),
  I 18, 27, 29, 31 (31 now gets 100% where NumPy got 97.4%), 37, 38.
- G lessons 1 to 5 (bandits) play all games at once as one tensor with PyTorch's random
  generator, so the random draws differ; the conclusions are the same.
- F 19: accumulating gradients works differently in autograd (the notes explain it).
- E 18 (MDS): the map comes out mirrored (a sign flip), which the chart code undoes.
- A few lessons print extra lines that show PyTorch's built-in version of the same thing
  (gradcheck, torch.optim.LBFGS, nn.MultiheadAttention, ...).
- H lesson 21: the NumPy notebook used np.trapezoid, which needs NumPy 2.0 (this machine has
  NumPy 1.26). It now uses np.trapz and runs; both versions give AUC = 0.885.
- I lesson 2 (byte-pair encoding) is string bookkeeping, not tensor math, so it stays
  plain Python.

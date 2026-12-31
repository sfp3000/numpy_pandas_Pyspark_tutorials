ML IN PURE PYTHON: 100 ALGORITHMS, SIMPLEST TO HARDEST
=======================================================

Every algorithm is written with plain Python lists, loops and the standard library (math, random, time,
collections, itertools). No NumPy, PyTorch, TensorFlow, scikit-learn or SciPy. matplotlib is used only to
draw the charts (steps 2 and 4); it never touches the algorithm code in step 3.

Each lesson has the usual 4 steps: 1. data creation, 2. visualize the data, 3. the algorithm in pure Python,
4. visualize the results, followed by 'What to notice' (matches the printed results) and 'Try it yourself'.

The same 100 lessons also exist in NumPy (subfolder pure_numpy) and PyTorch (subfolder pure_pytorch), with
the same file names, so each algorithm can be compared in all three styles. Each subfolder has its own README.

Level: 1 = first steps, 5 = hardest. Run each notebook top to bottom; later lessons in a file may reuse
functions from earlier lessons in the same file.

01_foundations_and_first_models.ipynb
  Pure Python ML 01: Foundations and First Models
    1. Mean, variance, standard deviation and z-scores  [Statistics, level 1]
    2. Min-max scaling and one-hot encoding  [Data preparation, level 1]
    3. Distances: Euclidean, Manhattan and cosine  [Math building block, level 1]
    4. Simple linear regression (closed form)  [Supervised (regression), level 1]
    5. Covariance and Pearson correlation  [Statistics, level 1]
    6. Confusion matrix, precision, recall and F1  [Evaluation, level 1]
    7. Baselines: majority class and mean predictor  [Evaluation, level 1]
    8. k-nearest neighbors classifier  [Supervised (classification), level 1]
    9. k-nearest neighbors regression  [Supervised (regression), level 1]
   10. Gradient descent on a one-variable function  [Optimization, level 1]

02_linear_models.ipynb
  Pure Python ML 02: Linear Models
   11. Linear regression with gradient descent  [Supervised (regression), level 1]
   12. Multiple linear regression with the normal equations  [Supervised (regression), level 2]
   13. Polynomial regression and overfitting  [Supervised (regression), level 2]
   14. Ridge regression (L2 regularization)  [Supervised (regression), level 2]
   15. Lasso with coordinate descent (L1 regularization)  [Supervised (regression), level 2]
   16. Batch, stochastic and mini-batch gradient descent  [Optimization, level 2]
   17. The perceptron  [Supervised (classification), level 1]
   18. Logistic regression  [Supervised (classification), level 2]
   19. Softmax regression (many classes)  [Supervised (classification), level 2]
   20. Linear support vector machine (Pegasos)  [Supervised (classification), level 2]

03_probability_and_evaluation.ipynb
  Pure Python ML 03: Probability, Bayes and Evaluation
   21. Gaussian Naive Bayes  [Supervised (classification), level 2]
   22. Multinomial Naive Bayes for spam filtering  [Supervised (text classification), level 2]
   23. Bayesian updating of a coin's bias (Beta-Binomial)  [Bayesian inference, level 2]
   24. Maximum likelihood and MAP estimation  [Statistics, level 2]
   25. Fisher's linear discriminant (LDA)  [Supervised (classification), level 2]
   26. Quadratic discriminant analysis (QDA)  [Supervised (classification), level 2]
   27. Markov chain text generator  [Generative model, level 2]
   28. Hidden Markov models: forward algorithm and Viterbi  [Sequence model, level 3]
   29. Monte Carlo estimation and the bootstrap  [Statistics, level 2]
   30. k-fold cross-validation and the ROC curve  [Evaluation, level 2]

04_trees_and_ensembles.ipynb
  Pure Python ML 04: Decision Trees and Ensembles
   31. Entropy, Gini impurity and the decision stump  [Supervised (classification), level 2]
   32. Decision tree classifier (CART)  [Supervised (classification), level 2]
   33. Regression tree  [Supervised (regression), level 2]
   34. Tree depth, overfitting and reduced-error pruning  [Supervised (classification), level 3]
   35. Bagging  [Ensemble, level 3]
   36. Random forest and permutation importance  [Ensemble, level 3]
   37. AdaBoost  [Ensemble (boosting), level 3]
   38. Gradient boosting for regression  [Ensemble (boosting), level 3]
   39. Gradient boosting for classification  [Ensemble (boosting), level 3]
   40. Isolation forest for anomaly detection  [Unsupervised (anomaly detection), level 3]

05_unsupervised_learning.ipynb
  Pure Python ML 05: Unsupervised Learning
   41. k-means clustering  [Unsupervised (clustering), level 2]
   42. k-means++ initialization and the elbow method  [Unsupervised (clustering), level 2]
   43. k-medoids: clustering that resists outliers  [Unsupervised (clustering), level 2]
   44. Hierarchical (agglomerative) clustering and the dendrogram  [Unsupervised (clustering), level 3]
   45. DBSCAN: density-based clustering  [Unsupervised (clustering), level 3]
   46. Gaussian mixture models with the EM algorithm  [Unsupervised (clustering), level 3]
   47. PCA with power iteration  [Unsupervised (dimensionality reduction), level 3]
   48. Mean shift  [Unsupervised (clustering), level 3]
   49. Apriori and association rules  [Unsupervised (pattern mining), level 2]
   50. Self-organizing map  [Unsupervised (neural map), level 3]

06_neural_networks.ipynb
  Pure Python ML 06: Neural Networks from Scratch
   51. Activation functions and their derivatives  [Building block, level 2]
   52. A two-layer network that solves XOR (backprop by hand)  [Supervised (classification), level 3]
   53. A multi-layer perceptron for many classes  [Supervised (classification), level 3]
   54. A scalar autograd engine  [Building block, level 3]
   55. A neural network built on the autograd engine  [Supervised (classification), level 3]
   56. Optimizers: SGD, momentum, RMSProp and Adam  [Optimization, level 3]
   57. Regularization: weight decay, dropout and early stopping  [Supervised (classification), level 3]
   58. Weight initialization and batch normalization  [Building block, level 3]
   59. Learning-rate schedules and warmup  [Optimization, level 3]
   60. Gradient checking  [Debugging, level 3]

07_convolution_sequences_and_attention.ipynb
  Pure Python ML 07: Convolution, Sequences, Words and Attention
   61. 1-D convolution, smoothing and pooling  [Building block, level 2]
   62. 2-D convolution: image filters and edge detection  [Building block, level 2]
   63. A tiny convolutional neural network (backprop by hand)  [Supervised (image classification), level 4]
   64. TF-IDF search engine  [Information retrieval, level 2]
   65. Word2vec: skip-gram with negative sampling  [Self-supervised (embeddings), level 3]
   66. A character-level recurrent neural network  [Self-supervised (language model), level 4]
   67. LSTM vs. plain RNN on a long-memory task  [Supervised (sequence), level 4]
   68. Scaled dot-product attention, masks and positional encoding  [Building block, level 3]
   69. Autoencoder with a 2-D bottleneck  [Unsupervised (representation learning), level 3]
   70. Greedy decoding vs. beam search  [Inference (decoding), level 3]

08_reinforcement_learning_and_games.ipynb
  Pure Python ML 08: Reinforcement Learning and Game Search
   71. Multi-armed bandits: epsilon-greedy  [Reinforcement learning, level 2]
   72. UCB1 and Thompson sampling  [Reinforcement learning, level 3]
   73. Value iteration on a grid world  [Reinforcement learning (planning), level 3]
   74. Policy iteration  [Reinforcement learning (planning), level 3]
   75. Monte Carlo control: learning blackjack  [Reinforcement learning, level 3]
   76. Q-learning on the cliff  [Reinforcement learning, level 3]
   77. SARSA vs. Q-learning: safe vs. optimal  [Reinforcement learning, level 3]
   78. REINFORCE: policy gradient on CartPole  [Reinforcement learning, level 4]
   79. Minimax with alpha-beta pruning (tic-tac-toe)  [Game search, level 3]
   80. Monte Carlo tree search (tic-tac-toe)  [Game search, level 4]

09_optimization_sampling_and_bayesian_methods.ipynb
  Pure Python ML 09: Optimization, Sampling and Bayesian Methods
   81. Simulated annealing for the traveling salesman  [Optimization (combinatorial), level 3]
   82. Genetic algorithm for the knapsack problem  [Optimization (evolutionary), level 3]
   83. Particle swarm optimization  [Optimization (swarm), level 3]
   84. Newton's method vs. gradient descent (logistic regression)  [Optimization (second order), level 3]
   85. Metropolis-Hastings MCMC  [Sampling, level 3]
   86. Gibbs sampling: denoising an image with an Ising model  [Sampling / probabilistic model, level 4]
   87. Gaussian process regression  [Bayesian (non-parametric), level 4]
   88. Bayesian linear regression  [Bayesian inference, level 3]
   89. Kernel SVM trained with SMO  [Supervised (classification), level 4]
   90. The Kalman filter  [State estimation, level 4]

10_modern_ai_from_scratch.ipynb
  Pure Python ML 10: Modern AI from Scratch
   91. Byte-pair encoding: how LLM tokenizers are built  [Tokenization, level 3]
   92. t-SNE: drawing high-dimensional data as a 2-D map  [Unsupervised (visualization), level 4]
   93. Matrix factorization for recommendations  [Recommender system, level 3]
   94. PageRank  [Graph algorithm, level 2]
   95. Label propagation: learning from a few labels  [Semi-supervised, level 3]
   96. A graph convolutional network (backprop by hand)  [Graph neural network, level 4]
   97. Evolution strategies: training a network without backprop  [Optimization (black-box), level 3]
   98. LoRA: low-rank fine-tuning  [Fine-tuning, level 4]
   99. A tiny GPT trained on names  [Self-supervised (language model), level 5]
  100. A tiny diffusion model for 2-D points  [Generative model, level 5]

Run times (pure Python is slow, which is part of the lesson): files 01-05, 08 and 09 run in under a
minute each; 06 and 07 take about 2 minutes; 10 takes about 4 minutes (the tiny GPT and the diffusion model).

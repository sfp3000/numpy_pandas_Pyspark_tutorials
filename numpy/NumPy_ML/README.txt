ML / DL / RL EXAMPLES - NUMPY ONLY (written from scratch)
=========================================================
Same section numbers as AI_ML_DL_RL_Outline.docx and the library versions in ..\ml_examples.
No scikit-learn, PyTorch or statsmodels: every algorithm's math is written out with NumPy.

FILES
  1_machine_learning_numpy.py        38 examples (~25 seconds)
      Regression (normal equation, Ridge, Lasso/Elastic Net by coordinate descent), logistic
      regression, k-NN, Naive Bayes, linear SVM, decision tree, K-Means, hierarchical, DBSCAN,
      GMM (EM), PCA (SVD), LDA, Apriori, Isolation Forest, self-training, bagging, random forest,
      AdaBoost, gradient boosting, stacking, voting, moving average, Holt-Winters, ARIMA (AR part),
      online and active learning, data prep, metrics, cross-validation, grid search
  2_deep_learning_numpy.py           18 examples (~15 seconds)
      Includes a tiny neural-network library (Dense, ReLU, Tanh, Dropout, and the optimizers
      SGD, Momentum, AdaGrad, RMSprop, Adam, AdamW)
      with hand-written backpropagation, checked against numerical gradients in example 2.1.6.
      Perceptron, MLP, one example per optimizer (2.2.2.1-2.2.2.6), learning rate, regularization, convolution + pooling,
      RNN with backpropagation through time, attention, autoencoder, GAN, GCN
  3_reinforcement_learning_numpy.py  11 examples (~1 minute)
      Bandits, policy/value iteration, Monte Carlo, TD, SARSA, Q-learning,
      DQN (NumPy neural network), REINFORCE (softmax policy)

HOW TO RUN (in PowerShell; any Python with NumPy works)
  cd C:\saad\claude\ml_examples_numpy
  python 1_machine_learning_numpy.py              (everything)
  python 1_machine_learning_numpy.py 1.3          (all of Ensemble Learning)
  python 1_machine_learning_numpy.py 1.2.1.1.1    (Linear Regression only)
  python 2_deep_learning_numpy.py 2.2.2           (all six optimizers)
  python 2_deep_learning_numpy.py 2.5             (RNN)
  python 3_reinforcement_learning_numpy.py 3.6    (Deep RL)

SKIPPED (too much code without a library)
  Machine learning:  SVR, One-Class SVM, t-SNE, UMAP, XGBoost, LightGBM, CatBoost,
                     SARIMA, AutoARIMA, Prophet, the MA part of ARIMA
  Deep learning:     batch normalization, CNN training (only the forward pass is shown),
                     LSTM, GRU, full Transformer, VAE, diffusion models, LLMs
  Reinforcement:     PPO, TRPO, DDPG, TD3, SAC, AlphaZero / MuZero

NOTE
  The datasets are synthetic (generated with NumPy), so scores differ from the library
  versions, which use scikit-learn's built-in datasets.

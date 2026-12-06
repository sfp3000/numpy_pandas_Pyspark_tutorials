"""
1. MACHINE LEARNING (ML), written from scratch with NumPy only.
Section numbers match AI_ML_DL_RL_Outline.docx.

Run everything:        python 1_machine_learning_numpy.py
Run one section:       python 1_machine_learning_numpy.py 1.3
Run one algorithm:     python 1_machine_learning_numpy.py 1.2.1.1.1

Skipped (too much code for NumPy only): SVR, One-Class SVM, t-SNE, UMAP, XGBoost, LightGBM,
CatBoost, SARIMA, AutoARIMA, Prophet.
"""
import sys
from itertools import combinations

import numpy as np

rng = np.random.default_rng(42)
EXAMPLES = {}


def example(number, name):
    def wrap(func):
        EXAMPLES[number] = (name, func)
        return func
    return wrap


# ============================================================
# SHARED HELPERS: synthetic data, splitting, scaling, metrics
# ============================================================
def make_regression(n=300):
    """8 features, but only the first 3 actually affect y (so Lasso can find them)."""
    X = rng.normal(size=(n, 8))
    y = 3 * X[:, 0] - 2 * X[:, 1] + 1.5 * X[:, 2] + rng.normal(0, 0.5, n)
    return X, y


def make_blobs(n=300, centers=3, dims=2, spread=1.0, seed=0):
    r = np.random.default_rng(seed)
    middles = r.uniform(-8, 8, (centers, dims))
    y = np.arange(n) % centers
    return middles[y] + r.normal(0, spread, (n, dims)), y


def make_moons(n=400, noise=0.25, seed=0):
    """Two interlocking half-circles: a classic non-linear problem."""
    r = np.random.default_rng(seed)
    t = r.uniform(0, np.pi, n)
    y = np.arange(n) % 2
    X = np.c_[np.where(y == 0, np.cos(t), 1 - np.cos(t)), np.where(y == 0, np.sin(t), 0.5 - np.sin(t))]
    return X + r.normal(0, noise, X.shape), y


def train_test_split(X, y, test=0.25, seed=0):
    idx = np.random.default_rng(seed).permutation(len(y))
    cut = int(len(y) * (1 - test))
    return X[idx[:cut]], X[idx[cut:]], y[idx[:cut]], y[idx[cut:]]


def standardize(X_train, X_test):
    mean, std = X_train.mean(0), X_train.std(0) + 1e-12
    return (X_train - mean) / std, (X_test - mean) / std


def rmse(y, pred):
    return np.sqrt(np.mean((y - pred) ** 2))


def r2(y, pred):
    return 1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2)


def accuracy(y, pred):
    return np.mean(y == pred)


def pairwise_dist(A, B):
    return np.sqrt(((A[:, None, :] - B[None, :, :]) ** 2).sum(-1))


def add_bias(X):
    return np.c_[np.ones(len(X)), X]


def regression_report(predict_fn):
    X, y = make_regression()
    X_tr, X_te, y_tr, y_te = train_test_split(X, y)
    pred = predict_fn(X_tr, y_tr, X_te)
    print(f"    RMSE = {rmse(y_te, pred):.3f}   R2 = {r2(y_te, pred):.3f}")


def classification_report(predict_fn, data=None):
    X, y = data if data is not None else make_moons()
    X_tr, X_te, y_tr, y_te = train_test_split(X, y)
    X_tr, X_te = standardize(X_tr, X_te)
    print(f"    Accuracy = {accuracy(y_te, predict_fn(X_tr, y_tr, X_te)):.3f}")


# ---------- reusable models (used by several examples) ----------
def logistic_fit(X, y, lr=0.1, epochs=500, l2=0.0, weights=None):
    """Logistic regression by gradient descent. Returns weights including bias."""
    Xb, w = add_bias(X), np.zeros(X.shape[1] + 1)
    weights = np.ones(len(y)) if weights is None else weights
    for _ in range(epochs):
        p = 1 / (1 + np.exp(-Xb @ w))
        w -= lr * (Xb.T @ ((p - y) * weights) / weights.sum() + l2 * np.r_[0, w[1:]])
    return w


def logistic_proba(w, X):
    return 1 / (1 + np.exp(-add_bias(X) @ w))


def gini(y):
    _, counts = np.unique(y, return_counts=True)
    p = counts / counts.sum()
    return 1 - np.sum(p ** 2)


def build_tree(X, y, max_depth=5, min_samples=5, n_features=None, task="clf", depth=0):
    """Decision tree as nested tuples: (feature, threshold, left, right) or a leaf value."""
    leaf = np.bincount(y).argmax() if task == "clf" else y.mean()
    if depth == max_depth or len(y) < min_samples or np.all(y == y[0]):
        return leaf
    impurity = gini if task == "clf" else np.var
    features = rng.choice(X.shape[1], n_features, replace=False) if n_features else range(X.shape[1])
    best = None
    for f in features:
        for t in np.unique(np.percentile(X[:, f], np.arange(10, 100, 10))):  # 9 candidate thresholds
            left = X[:, f] <= t
            if left.all() or not left.any():
                continue
            score = impurity(y[left]) * left.sum() + impurity(y[~left]) * (~left).sum()
            if best is None or score < best[0]:
                best = (score, f, t, left)
    if best is None:
        return leaf
    _, f, t, left = best
    return (f, t, build_tree(X[left], y[left], max_depth, min_samples, n_features, task, depth + 1),
            build_tree(X[~left], y[~left], max_depth, min_samples, n_features, task, depth + 1))


def tree_predict(tree, X):
    def one(node, x):
        while isinstance(node, tuple):
            f, t, left, right = node
            node = left if x[f] <= t else right
        return node
    return np.array([one(tree, x) for x in X])


def kmeans(X, k, iters=100, restarts=10):
    """Runs K-Means from several random starts and keeps the tightest result."""
    best = None
    for seed in range(restarts):
        centers = X[np.random.default_rng(seed).choice(len(X), k, replace=False)]
        for _ in range(iters):
            labels = pairwise_dist(X, centers).argmin(1)
            new = np.array([X[labels == j].mean(0) if np.any(labels == j) else centers[j] for j in range(k)])
            if np.allclose(new, centers):
                break
            centers = new
        inertia = np.sum((X - centers[labels]) ** 2)  # total squared distance to own center
        if best is None or inertia < best[0]:
            best = (inertia, labels, centers)
    return best[1], best[2]


def silhouette(X, labels):
    D = pairwise_dist(X, X)
    scores = []
    for i in range(len(X)):
        same = labels == labels[i]
        a = D[i, same].sum() / max(same.sum() - 1, 1)
        b = min(D[i, labels == c].mean() for c in set(labels) if c != labels[i])
        scores.append((b - a) / max(a, b))
    return np.mean(scores)


def seasonal_series(n=120):
    t = np.arange(n)
    return 50 + 0.5 * t + 10 * np.sin(2 * np.pi * t / 12) + np.random.default_rng(0).normal(0, 2, n)


# ============================================================
# 1.2.1.1  REGRESSION
# ============================================================
@example("1.2.1.1.1", "Linear Regression (normal equation)")
def linear_regression():
    def fit_predict(X_tr, y_tr, X_te):
        w = np.linalg.lstsq(add_bias(X_tr), y_tr, rcond=None)[0]  # solves (X'X) w = X'y
        return add_bias(X_te) @ w
    regression_report(fit_predict)


@example("1.2.1.1.2", "Polynomial Regression")
def polynomial_regression():
    x = np.linspace(-3, 3, 100)
    y = 0.5 * x ** 3 - x ** 2 + 2 + rng.normal(0, 1, 100)
    for degree in [1, 3, 9]:
        X = np.vander(x, degree + 1)  # columns x^degree ... x^1, x^0
        w = np.linalg.lstsq(X, y, rcond=None)[0]
        print(f"    Degree {degree}: training RMSE = {rmse(y, X @ w):.3f}")
    print("    (degree 3 matches the true curve; degree 9 starts fitting noise = overfitting)")


@example("1.2.1.1.3", "Ridge Regression (L2)")
def ridge_regression():
    def fit_predict(X_tr, y_tr, X_te, alpha=1.0):
        Xb = add_bias(X_tr)
        penalty = alpha * np.eye(Xb.shape[1])
        penalty[0, 0] = 0  # don't shrink the bias
        w = np.linalg.solve(Xb.T @ Xb + penalty, Xb.T @ y_tr)  # w = (X'X + alpha*I)^-1 X'y
        return add_bias(X_te) @ w
    regression_report(fit_predict)


def coordinate_descent(X, y, alpha, l1_ratio, iters=200):
    """Shared by Lasso (l1_ratio=1) and Elastic Net (0 < l1_ratio < 1)."""
    n, d = X.shape
    w, b = np.zeros(d), y.mean()
    for _ in range(iters):
        for j in range(d):
            residual = y - b - X @ w + X[:, j] * w[j]
            rho = X[:, j] @ residual / n
            w[j] = np.sign(rho) * max(abs(rho) - alpha * l1_ratio, 0) / (X[:, j] @ X[:, j] / n + alpha * (1 - l1_ratio))
    return w, b


@example("1.2.1.1.4", "Lasso Regression (L1)")
def lasso_regression():
    X, y = make_regression()
    X_tr, X_te, y_tr, y_te = train_test_split(X, y)
    w, b = coordinate_descent(X_tr, y_tr, alpha=0.1, l1_ratio=1.0)
    print(f"    RMSE = {rmse(y_te, X_te @ w + b):.3f}")
    print(f"    Coefficients = {np.round(w, 2)}  (only the first 3 features matter; the rest are ~0)")


@example("1.2.1.1.5", "Elastic Net")
def elastic_net():
    X, y = make_regression()
    X_tr, X_te, y_tr, y_te = train_test_split(X, y)
    w, b = coordinate_descent(X_tr, y_tr, alpha=0.1, l1_ratio=0.5)
    print(f"    RMSE = {rmse(y_te, X_te @ w + b):.3f}   Coefficients = {np.round(w, 2)}")


# ============================================================
# 1.2.1.2  CLASSIFICATION
# ============================================================
@example("1.2.1.2.1", "Logistic Regression")
def logistic_regression():
    classification_report(lambda X_tr, y_tr, X_te: (logistic_proba(logistic_fit(X_tr, y_tr), X_te) > 0.5).astype(int),
                          data=make_blobs(400, centers=2, spread=3.0))


@example("1.2.1.2.2", "k-NN (k-Nearest Neighbors)")
def knn():
    def fit_predict(X_tr, y_tr, X_te, k=7):
        nearest = np.argsort(pairwise_dist(X_te, X_tr), axis=1)[:, :k]
        return np.array([np.bincount(row).argmax() for row in y_tr[nearest]])
    classification_report(fit_predict)


@example("1.2.1.2.3", "Naive Bayes (Gaussian)")
def naive_bayes():
    def fit_predict(X_tr, y_tr, X_te):
        classes = np.unique(y_tr)
        log_scores = []
        for c in classes:
            Xc = X_tr[y_tr == c]
            mean, var = Xc.mean(0), Xc.var(0) + 1e-9
            log_likelihood = -0.5 * np.sum(np.log(2 * np.pi * var) + (X_te - mean) ** 2 / var, axis=1)
            log_scores.append(np.log(len(Xc) / len(X_tr)) + log_likelihood)  # prior x likelihood
        return classes[np.argmax(log_scores, axis=0)]
    classification_report(fit_predict)


@example("1.2.1.2.4", "SVM (linear, Pegasos sub-gradient method)")
def svm():
    def fit_predict(X_tr, y_tr, X_te, lam=0.01, epochs=20):
        Xb, ys, w, t = add_bias(X_tr), np.where(y_tr == 1, 1, -1), np.zeros(X_tr.shape[1] + 1), 0
        for _ in range(epochs):
            for i in rng.permutation(len(ys)):
                t += 1
                eta = 1 / (lam * t)
                margin = ys[i] * (Xb[i] @ w)
                w *= (1 - eta * lam)
                if margin < 1:  # point is inside the margin: push the boundary away from it
                    w += eta * ys[i] * Xb[i]
        return (add_bias(X_te) @ w > 0).astype(int)
    classification_report(fit_predict, data=make_blobs(400, centers=2, spread=3.0))


@example("1.2.1.2.5", "Decision Tree")
def decision_tree():
    classification_report(lambda X_tr, y_tr, X_te: tree_predict(build_tree(X_tr, y_tr, max_depth=5), X_te))


# ============================================================
# 1.2.2  UNSUPERVISED LEARNING
# ============================================================
@example("1.2.2.1.1", "K-Means")
def kmeans_example():
    X, _ = make_blobs(300, centers=4)
    labels, _ = kmeans(X, 4)
    print(f"    Cluster sizes = {np.bincount(labels)}   Silhouette = {silhouette(X, labels):.3f}")


@example("1.2.2.1.2", "Hierarchical Clustering (average linkage)")
def hierarchical():
    X, _ = make_blobs(60, centers=3)
    D = pairwise_dist(X, X)
    clusters = [[i] for i in range(len(X))]  # start: every point is its own cluster
    while len(clusters) > 3:
        a, b = min(combinations(range(len(clusters)), 2),
                   key=lambda p: D[np.ix_(clusters[p[0]], clusters[p[1]])].mean())
        clusters[a] += clusters.pop(b)  # merge the two closest clusters
    print(f"    Cluster sizes = {sorted(len(c) for c in clusters)}")


@example("1.2.2.1.3", "DBSCAN")
def dbscan():
    X, _ = make_moons(300, noise=0.06)
    eps, min_pts = 0.2, 5
    neighbors = [np.where(row <= eps)[0] for row in pairwise_dist(X, X)]
    labels, cluster = np.full(len(X), -1), 0
    for i in range(len(X)):
        if labels[i] != -1 or len(neighbors[i]) < min_pts:
            continue
        labels[i], queue = cluster, list(neighbors[i])
        while queue:  # grow the cluster through dense neighbors
            j = queue.pop()
            if labels[j] == -1:
                labels[j] = cluster
                if len(neighbors[j]) >= min_pts:
                    queue.extend(neighbors[j])
        cluster += 1
    print(f"    Clusters found = {cluster}   Noise points = {int(np.sum(labels == -1))}")


@example("1.2.2.1.4", "GMM (Gaussian Mixture Model) with EM (Expectation-Maximization)")
def gmm():
    X, _ = make_blobs(300, centers=3)
    k, n, d = 3, *X.shape
    _, means = kmeans(X, k)
    covs, weights = np.array([np.eye(d)] * k), np.full(k, 1 / k)
    for _ in range(50):
        # E-step: probability each point belongs to each bell curve
        dens = np.array([w * np.exp(-0.5 * np.sum((X - m) @ np.linalg.inv(c) * (X - m), 1))
                         / np.sqrt((2 * np.pi) ** d * np.linalg.det(c)) for w, m, c in zip(weights, means, covs)]).T
        resp = dens / dens.sum(1, keepdims=True)
        # M-step: re-estimate each bell curve from its weighted points
        Nk = resp.sum(0)
        weights, means = Nk / n, (resp.T @ X) / Nk[:, None]
        covs = np.array([((resp[:, j, None] * (X - means[j])).T @ (X - means[j])) / Nk[j] + 1e-6 * np.eye(d) for j in range(k)])
    print(f"    Mixture weights = {np.round(weights, 2)}")
    print(f"    Probabilities for first point = {np.round(resp[0], 3)}")


@example("1.2.2.2.1", "PCA (Principal Component Analysis) via SVD")
def pca():
    X, _ = make_blobs(300, centers=3, dims=10)
    Xc = X - X.mean(0)
    _, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    explained = S ** 2 / np.sum(S ** 2)
    reduced = Xc @ Vt[:2].T  # project onto the top 2 directions
    print(f"    10 features -> 2 components {reduced.shape}, variance kept = {explained[:2].sum():.1%}")


@example("1.2.2.2.4", "LDA (Linear Discriminant Analysis)")
def lda():
    X, y = make_blobs(300, centers=3, dims=4, spread=2.0)
    mean = X.mean(0)
    Sw = sum((X[y == c] - X[y == c].mean(0)).T @ (X[y == c] - X[y == c].mean(0)) for c in range(3))  # within-class
    Sb = sum((y == c).sum() * np.outer(X[y == c].mean(0) - mean, X[y == c].mean(0) - mean) for c in range(3))  # between
    vals, vecs = np.linalg.eig(np.linalg.inv(Sw) @ Sb)
    W = vecs[:, np.argsort(-vals.real)[:2]].real
    Z = X @ W
    centers = np.array([Z[y == c].mean(0) for c in range(3)])
    print(f"    4D -> 2D; nearest-center accuracy in 2D = {accuracy(y, pairwise_dist(Z, centers).argmin(1)):.3f}")


@example("1.2.2.3.1", "Apriori (association rules)")
def apriori():
    baskets = [{"bread", "milk"}, {"bread", "butter", "milk"}, {"beer", "chips"},
               {"bread", "butter"}, {"milk", "butter", "bread"}, {"beer", "chips", "milk"}]
    support = lambda s: sum(s <= b for b in baskets) / len(baskets)
    frequent = [frozenset([i]) for i in sorted(set().union(*baskets)) if support({i}) >= 0.4]
    size = 2
    while frequent:
        print(f"    Frequent {size - 1}-item sets: " + ", ".join(f"{set(s)} ({support(s):.0%})" for s in frequent))
        frequent = [c for c in {a | b for a, b in combinations(frequent, 2) if len(a | b) == size} if support(c) >= 0.4]
        size += 1
    print(f"    Rule bread -> butter: confidence = {support({'bread', 'butter'}) / support({'bread'}):.0%}")


@example("1.2.2.4.1", "Isolation Forest")
def isolation_forest():
    X = np.vstack([rng.normal(0, 1, (200, 2)), rng.uniform(-6, 6, (10, 2))])  # last 10 are outliers
    c = lambda n: 2 * (np.log(n - 1) + 0.5772) - 2 * (n - 1) / n if n > 1 else 0  # average path length

    def path_length(x, data, depth=0):
        if depth >= 10 or len(data) <= 1:
            return depth + c(len(data))
        f = rng.integers(data.shape[1])
        lo, hi = data[:, f].min(), data[:, f].max()
        if lo == hi:
            return depth
        split = rng.uniform(lo, hi)  # random cut: outliers get isolated after few cuts
        side = data[:, f] <= split
        return path_length(x, data[side] if x[f] <= split else data[~side], depth + 1)

    samples = [X[rng.choice(len(X), 128, replace=False)] for _ in range(100)]
    scores = np.array([2 ** (-np.mean([path_length(x, s) for s in samples]) / c(128)) for x in X])
    flagged = scores > np.percentile(scores, 95)
    print(f"    Outliers flagged = {flagged.sum()}; of the 10 planted, caught = {flagged[-10:].sum()}")


@example("1.2.3", "Semi-Supervised Learning (self-training)")
def semi_supervised():
    X, y = make_blobs(400, centers=2, spread=3.0)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y)
    X_tr, X_te = standardize(X_tr, X_te)
    labeled = rng.random(len(y_tr)) < 0.05  # only 5% of labels are known
    y_work = y_tr.copy()
    print(f"    Starting with {labeled.sum()} labels")
    for round_ in range(5):
        w = logistic_fit(X_tr[labeled], y_work[labeled])
        p = logistic_proba(w, X_tr)
        confident = (~labeled) & ((p > 0.95) | (p < 0.05))
        y_work[confident] = (p[confident] > 0.5).astype(int)  # trust the model's confident guesses
        labeled |= confident
        print(f"    Round {round_ + 1}: {labeled.sum()} labels, test accuracy = {accuracy(y_te, (logistic_proba(w, X_te) > 0.5).astype(int)):.3f}")


# ============================================================
# 1.3  ENSEMBLE LEARNING (on the non-linear "moons" data)
# ============================================================
def bagged_trees(X_tr, y_tr, X_te, n_trees=50, n_features=None):
    votes = []
    for _ in range(n_trees):
        idx = rng.integers(0, len(y_tr), len(y_tr))  # bootstrap sample (with replacement)
        votes.append(tree_predict(build_tree(X_tr[idx], y_tr[idx], max_depth=6, n_features=n_features), X_te))
    return (np.mean(votes, axis=0) > 0.5).astype(int)


@example("1.3.1", "Bagging (Bootstrap Aggregating)")
def bagging():
    classification_report(bagged_trees)


@example("1.3.1.1", "Random Forest")
def random_forest():
    classification_report(lambda X_tr, y_tr, X_te: bagged_trees(X_tr, y_tr, X_te, n_features=1))  # random feature per split


@example("1.3.2.1", "AdaBoost (Adaptive Boosting) with decision stumps")
def adaboost():
    def fit_predict(X_tr, y_tr, X_te, rounds=50):
        ys, w = np.where(y_tr == 1, 1, -1), np.full(len(y_tr), 1 / len(y_tr))
        score = np.zeros(len(X_te))
        for _ in range(rounds):
            best = None
            for f in range(X_tr.shape[1]):  # find the best one-split "stump"
                for t in np.percentile(X_tr[:, f], np.arange(5, 100, 5)):
                    for sign in (1, -1):
                        pred = np.where(X_tr[:, f] <= t, sign, -sign)
                        err = w[pred != ys].sum()
                        if best is None or err < best[0]:
                            best = (err, f, t, sign, pred)
            err, f, t, sign, pred = best
            alpha = 0.5 * np.log((1 - err) / (err + 1e-12))  # better stumps get a bigger say
            w *= np.exp(-alpha * ys * pred)                  # boost weights of misclassified points
            w /= w.sum()
            score += alpha * np.where(X_te[:, f] <= t, sign, -sign)
        return (score > 0).astype(int)
    classification_report(fit_predict)


@example("1.3.2.2", "GBM (Gradient Boosting Machine), regression")
def gbm():
    def fit_predict(X_tr, y_tr, X_te, rounds=100, lr=0.1):
        pred_tr, pred_te = np.full(len(y_tr), y_tr.mean()), np.full(len(X_te), y_tr.mean())
        for _ in range(rounds):
            tree = build_tree(X_tr, y_tr - pred_tr, max_depth=3, task="reg")  # fit the remaining errors
            pred_tr += lr * tree_predict(tree, X_tr)
            pred_te += lr * tree_predict(tree, X_te)
        return pred_te
    regression_report(fit_predict)


@example("1.3.3", "Stacking")
def stacking():
    X, y = make_moons()
    X_tr, X_te, y_tr, y_te = train_test_split(X, y)
    X_tr, X_te = standardize(X_tr, X_te)
    X_base, X_meta, y_base, y_meta = train_test_split(X_tr, y_tr, test=0.4)

    def base_models(X_fit, y_fit, X_out):
        knn = np.array([np.bincount(r).argmax() for r in y_fit[np.argsort(pairwise_dist(X_out, X_fit), 1)[:, :7]]])
        tree = tree_predict(build_tree(X_fit, y_fit, max_depth=5), X_out)
        logit = logistic_proba(logistic_fit(X_fit, y_fit), X_out)
        return np.c_[knn, tree, logit]

    meta_w = logistic_fit(base_models(X_base, y_base, X_meta), y_meta)  # meta-model learns how to combine them
    pred = logistic_proba(meta_w, base_models(X_tr, y_tr, X_te)) > 0.5
    print(f"    Accuracy = {accuracy(y_te, pred.astype(int)):.3f}")


@example("1.3.4", "Voting")
def voting():
    def fit_predict(X_tr, y_tr, X_te):
        knn = np.array([np.bincount(r).argmax() for r in y_tr[np.argsort(pairwise_dist(X_te, X_tr), 1)[:, :7]]])
        tree = tree_predict(build_tree(X_tr, y_tr, max_depth=5), X_te)
        logit = (logistic_proba(logistic_fit(X_tr, y_tr), X_te) > 0.5).astype(int)
        return ((knn + tree + logit) >= 2).astype(int)  # majority of 3 votes
    classification_report(fit_predict)


# ============================================================
# 1.4  TIME SERIES FORECASTING (train on 108 points, forecast the last 12)
# ============================================================
def forecast_report(pred, test):
    print(f"    12-step forecast RMSE = {rmse(test, np.asarray(pred)):.2f}")


@example("1.4.1", "MA (Moving Average)")
def moving_average():
    y = seasonal_series()
    forecast_report(np.full(12, y[-24:-12].mean()), y[-12:])


@example("1.4.2", "Exponential Smoothing and Holt-Winters")
def holt_winters():
    y = seasonal_series()
    train, test, m = y[:-12], y[-12:], 12
    level = train[0]
    for value in train:  # simple exponential smoothing
        level = 0.3 * value + 0.7 * level
    print("    Simple exponential smoothing:")
    forecast_report(np.full(12, level), test)

    alpha, beta, gamma = 0.3, 0.05, 0.3  # fixed smoothing settings (real libraries optimize these)
    level, trend = train[:m].mean(), (train[m:2 * m].mean() - train[:m].mean()) / m
    season = list(train[:m] - level)
    for t, value in enumerate(train):
        s, last_level = season[t % m], level
        level = alpha * (value - s) + (1 - alpha) * (level + trend)
        trend = beta * (level - last_level) + (1 - beta) * trend
        season[t % m] = gamma * (value - level) + (1 - gamma) * s
    print("    Holt-Winters (level + trend + seasonality):")
    forecast_report([level + (h + 1) * trend + season[(len(train) + h) % m] for h in range(12)], test)


@example("1.4.3", "ARIMA (simplified: AR model on the differenced series)")
def arima():
    y = seasonal_series()
    train, test, p = y[:-12], y[-12:], 13  # 13 past changes covers one full season
    diff = np.diff(train)  # "I" = integrated: model the changes, not the levels
    X = np.array([diff[i:i + p][::-1] for i in range(len(diff) - p)])
    coefs = np.linalg.lstsq(add_bias(X), diff[p:], rcond=None)[0]  # "AR" = regress on own past
    history, last, forecast = list(diff), train[-1], []
    for _ in range(12):
        change = coefs[0] + coefs[1:] @ np.array(history[-p:][::-1])
        history.append(change)
        last += change
        forecast.append(last)
    forecast_report(forecast, test)
    print("    (the MA part of ARIMA needs non-linear fitting and is left out)")


# ============================================================
# 1.5  OTHER LEARNING APPROACHES
# ============================================================
@example("1.5.2", "Online Learning (SGD, one chunk at a time)")
def online_learning():
    X, y = make_blobs(600, centers=2, spread=3.0)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y)
    X_tr, X_te = standardize(X_tr, X_te)
    w = np.zeros(3)
    for chunk, start in enumerate(range(0, len(y_tr), 90)):  # data arrives 90 rows at a time
        Xb, yc = add_bias(X_tr[start:start + 90]), y_tr[start:start + 90]
        for _ in range(20):
            w -= 0.1 * Xb.T @ (1 / (1 + np.exp(-Xb @ w)) - yc) / len(yc)
        print(f"    After chunk {chunk + 1}: accuracy = {accuracy(y_te, (logistic_proba(w, X_te) > 0.5).astype(int)):.3f}")


@example("1.5.3", "Active Learning (uncertainty sampling)")
def active_learning():
    X, y = make_moons()
    X_tr, X_te, y_tr, y_te = train_test_split(X, y)
    X_tr, X_te = standardize(X_tr, X_te)
    features = lambda A: np.c_[A, A ** 2, A[:, :1] * A[:, 1:]]  # add curved features for the moons
    labeled = list(rng.choice(len(y_tr), 6, replace=False))
    for round_ in range(5):
        w = logistic_fit(features(X_tr[labeled]), y_tr[labeled], epochs=2000)
        acc = accuracy(y_te, (logistic_proba(w, features(X_te)) > 0.5).astype(int))
        print(f"    Round {round_ + 1}: {len(labeled)} labels, accuracy = {acc:.3f}")
        uncertainty = np.abs(logistic_proba(w, features(X_tr)) - 0.5)
        uncertainty[labeled] = np.inf
        labeled += list(np.argsort(uncertainty)[:6])  # "ask a human" about the 6 least certain points


# ============================================================
# 1.6  FEATURE ENGINEERING AND DATA PREPARATION
# ============================================================
@example("1.6.1", "Data Cleaning, Encoding and Scaling")
def data_preparation():
    sector = np.array(["Tech", "Energy", "Tech", "", "Health"])
    price = np.array([150.0, np.nan, 320.0, 45.0, 99.0])
    price_filled = np.where(np.isnan(price), np.nanmedian(price), price)  # fill missing with the median
    values, counts = np.unique(sector[sector != ""], return_counts=True)
    sector_filled = np.where(sector == "", values[counts.argmax()], sector)  # fill missing with the most common
    categories = np.unique(sector_filled)
    one_hot = (sector_filled[:, None] == categories).astype(int)
    scaled = (price_filled - price_filled.mean()) / price_filled.std()
    print(f"    Price filled  = {price_filled}")
    print(f"    Price scaled  = {np.round(scaled, 2)}")
    print(f"    Sector filled = {sector_filled}")
    print(f"    One-hot columns {categories.tolist()}:")
    print("\n".join("      " + str(row) for row in one_hot))


@example("1.6.4", "Feature Selection (correlation with target)")
def feature_selection():
    X, y = make_regression()
    corr = np.array([abs(np.corrcoef(X[:, j], y)[0, 1]) for j in range(X.shape[1])])
    print(f"    |Correlation| per feature = {np.round(corr, 2)}")
    print(f"    Top 3 features = {np.argsort(-corr)[:3]}  (the true ones are 0, 1, 2)")


@example("1.6.5", "Handling Imbalanced Data (class weights)")
def imbalanced():
    r = np.random.default_rng(1)
    X = np.vstack([r.normal(0, 1, (970, 2)), r.normal(1.5, 1, (30, 2))])  # only 3% positives
    y = np.r_[np.zeros(970, int), np.ones(30, int)]
    for label, weights in [("none", None), ("balanced", np.where(y == 1, 970 / 30, 1.0))]:
        pred = (logistic_proba(logistic_fit(X, y, weights=weights, epochs=2000), X) > 0.5).astype(int)
        print(f"    Class weights {label:<8}: recall on rare class = {pred[y == 1].mean():.2f}")


# ============================================================
# 1.7  MODEL EVALUATION
# ============================================================
@example("1.7.1", "Regression Metrics")
def regression_metrics():
    y = np.array([3.0, 5.0, 2.5, 7.0])
    pred = np.array([2.5, 5.0, 3.0, 8.0])
    print(f"    MAE = {np.mean(np.abs(y - pred)):.3f}   MSE = {np.mean((y - pred) ** 2):.3f}   "
          f"RMSE = {rmse(y, pred):.3f}   R2 = {r2(y, pred):.3f}")


@example("1.7.2", "Classification Metrics")
def classification_metrics():
    X, y = make_blobs(400, centers=2, spread=3.0)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y)
    X_tr, X_te = standardize(X_tr, X_te)
    proba = logistic_proba(logistic_fit(X_tr, y_tr), X_te)
    pred = (proba > 0.5).astype(int)
    tp, fp = np.sum((pred == 1) & (y_te == 1)), np.sum((pred == 1) & (y_te == 0))
    fn, tn = np.sum((pred == 0) & (y_te == 1)), np.sum((pred == 0) & (y_te == 0))
    precision, recall = tp / (tp + fp), tp / (tp + fn)
    ranks = np.argsort(np.argsort(proba)) + 1  # ROC-AUC = chance a positive scores above a negative
    auc = (ranks[y_te == 1].sum() - (y_te == 1).sum() * ((y_te == 1).sum() + 1) / 2) / ((y_te == 1).sum() * (y_te == 0).sum())
    print(f"    Confusion matrix  [[TN FP] [FN TP]] = [[{tn} {fp}] [{fn} {tp}]]")
    print(f"    Accuracy = {accuracy(y_te, pred):.3f}  Precision = {precision:.3f}  Recall = {recall:.3f}  "
          f"F1 = {2 * precision * recall / (precision + recall):.3f}  ROC-AUC = {auc:.3f}")


@example("1.7.3", "Clustering Metric (Silhouette score)")
def clustering_metric():
    X, _ = make_blobs(200, centers=3)
    for k in [2, 3, 4, 5]:
        print(f"    k = {k}: silhouette = {silhouette(X, kmeans(X, k)[0]):.3f}")
    print("    (highest score at k = 3, the true number of groups)")


@example("1.7.4", "Cross-Validation (k-fold)")
def cross_validation():
    X, y = make_moons()
    folds = np.array_split(rng.permutation(len(y)), 5)
    scores = []
    for i in range(5):
        test = folds[i]
        train = np.concatenate([f for j, f in enumerate(folds) if j != i])
        tree = build_tree(X[train], y[train], max_depth=5)
        scores.append(accuracy(y[test], tree_predict(tree, X[test])))
    print(f"    5-fold accuracy = {np.round(scores, 3)}  mean = {np.mean(scores):.3f}")


@example("1.7.5", "Hyperparameter Tuning (grid search)")
def hyperparameter_tuning():
    X, y = make_moons()
    X_tr, X_te, y_tr, y_te = train_test_split(X, y)
    X_fit, X_val, y_fit, y_val = train_test_split(X_tr, y_tr, test=0.3)
    results = {}
    for depth in [1, 2, 4, 6, 10]:
        for min_samples in [2, 10]:
            tree = build_tree(X_fit, y_fit, max_depth=depth, min_samples=min_samples)
            results[(depth, min_samples)] = accuracy(y_val, tree_predict(tree, X_val))
    best = max(results, key=results.get)
    final = build_tree(X_tr, y_tr, max_depth=best[0], min_samples=best[1])
    print(f"    Best (max_depth, min_samples) = {best}; test accuracy = {accuracy(y_te, tree_predict(final, X_te)):.3f}")


def main():
    prefix = sys.argv[1] if len(sys.argv) > 1 else ""
    selected = [n for n in EXAMPLES if n == prefix or n.startswith(prefix + ".") or not prefix]
    if not selected:
        print(f"No example numbered {prefix}. Available: {', '.join(EXAMPLES)}")
        return
    for number in selected:
        name, func = EXAMPLES[number]
        print(f"\n{number}  {name}")
        func()


if __name__ == "__main__":
    main()

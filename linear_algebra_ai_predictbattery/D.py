# Part D
%store -r X y feature_names rank_X
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

np.set_printoptions(precision=4, suppress=True)

# ---------------- Linear transformation: standardization T(x) = S(x - mean) ----------------
mu = X.mean(axis=0)
sigma = X.std(axis=0)
S = np.diag(1 / sigma)                    # linear part: S = diag(1/std)

X_centered = X - mu
X_transformed = X_centered @ S            # apply T to every row
print("X_transformed shape:", X_transformed.shape)

# Show the transformation applied to ONE real data point
sample_idx = 0
print("Before:", X[sample_idx])
print("After: ", X_transformed[sample_idx])

# ---------------- Train / test split (80 / 20) ----------------
rng = np.random.default_rng(42)
n = X_transformed.shape[0]
perm = rng.permutation(n)
train_size = int(0.8 * n)
train_idx, test_idx = perm[:train_size], perm[train_size:]
X_train, X_test = X_transformed[train_idx], X_transformed[test_idx]
y_train, y_test = y[train_idx], y[test_idx]
print("Train:", X_train.shape, " Test:", X_test.shape)

%store X_transformed
%store X_train
%store X_test
%store y_train
%store y_test
print("Saved X_transformed, X_train, X_test, y_train, y_test for Part E.")


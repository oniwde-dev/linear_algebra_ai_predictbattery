# Part C
%store -r X XtX feature_names
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

np.set_printoptions(precision=4, suppress=True)

# ---------------- Rank of the design matrix ----------------
rank_X = np.linalg.matrix_rank(X)
n_samples, n_features = X.shape
print(f"X is {n_samples} x {n_features}.  rank(X) = {rank_X}")

# ---------------- Are the columns linearly independent? ----------------
if rank_X == n_features:
    print("Full column rank: the columns of X are linearly independent, so no feature is a")
    print(f"linear combination of the others and the column space has dimension {rank_X}.")
else:
    print(f"Rank deficient: only {rank_X} independent columns out of {n_features}.")
    print("Some features are redundant (linear combinations of others).")

    %store rank_X
print("Saved rank_X for Part D.")


# Part G
%store -r C eigvals eigvecs X_train X_test y_train y_test

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

np.set_printoptions(precision=4, suppress=True)

# ---------------- V (eigenvector matrix) and Lambda (diagonal eigenvalue matrix) ----------------
V = eigvecs
Lambda = np.diag(eigvals)

# ---------------- Verify orthogonality and reconstruction ----------------
reconstructed_C = V @ Lambda @ V.T
print("V^T V = I ?", np.allclose(V.T @ V, np.eye(V.shape[0])))
print("Reconstruction matches C ?", np.allclose(C, reconstructed_C))

# ---------------- Choose k: smallest number of components explaining >= 95% of variance ----------------
explained_var_ratio = eigvals / eigvals.sum()
cum_var = np.cumsum(explained_var_ratio)
k = int(np.argmax(cum_var >= 0.95)) + 1
print(f"k = {k}, cumulative variance explained = {cum_var[k - 1] * 100:.2f}%")

# ---------------- Project the data onto the top-k eigenvectors (a linear transformation) ----------------
V_k = V[:, :k]
Z_train = X_train @ V_k
Z_test = X_test @ V_k
print("Z_train shape:", Z_train.shape)

# Visualize the data projected onto the first two principal components
plt.scatter(Z_train[:, 0], Z_train[:, 1], c=y_train, cmap="viridis")
plt.xlabel("PC1"); plt.ylabel("PC2"); plt.colorbar(label="battery drain (mAh)")
plt.title("Data projected onto the eigenbasis")
plt.show()

%store V_k
%store Z_train
%store Z_test
print("Saved V_k, Z_train, Z_test for Part H.")
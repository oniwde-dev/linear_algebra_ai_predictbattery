# Part F
%store -r X_train X_test y_train y_test feature_names

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

np.set_printoptions(precision=4, suppress=True)

# ---------------- Covariance matrix of the standardized training features ----------------
C = np.cov(X_train, rowvar=False)
print("C shape:", C.shape)
print("Symmetric?", np.allclose(C, C.T))

# ---------------- Eigen-decomposition (C is symmetric, so use eigh) ----------------
eigvals, eigvecs = np.linalg.eigh(C)
order = np.argsort(eigvals)[::-1]          # sort largest to smallest
eigvals, eigvecs = eigvals[order], eigvecs[:, order]

# ---------------- Verify C v = lambda v for the leading eigenpair ----------------
v1, lam1 = eigvecs[:, 0], eigvals[0]
error = np.max(np.abs(C @ v1 - lam1 * v1))
print("max|C v1 - lambda1 v1| =", error)

# ---------------- Eigenvalue, explained variance, cumulative explained variance ----------------
explained_var_ratio = eigvals / eigvals.sum()
cum_var = np.cumsum(explained_var_ratio)

pca_table = pd.DataFrame({
    "PC": [f"PC{i + 1}" for i in range(len(eigvals))],
    "Eigenvalue": eigvals.round(4),
    "Explained variance (%)": (explained_var_ratio * 100).round(2),
    "Cumulative explained variance (%)": (cum_var * 100).round(2),
})
print(pca_table.to_string(index=False))

k_95 = int(np.argmax(cum_var >= 0.95)) + 1
print(f"Components needed for >= 95% variance: {k_95}")

# ---------------- Plots: scree plot and cumulative explained variance ----------------
pcs = np.arange(1, len(eigvals) + 1)
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

# Scree plot
axes[0].plot(pcs, eigvals, "o-")
axes[0].axhline(1, color="gray", linestyle="--", linewidth=1, label="eigenvalue = 1")
axes[0].set_xlabel("Principal component"); axes[0].set_ylabel("Eigenvalue")
axes[0].set_title("Scree plot"); axes[0].set_xticks(pcs); axes[0].legend()

# Cumulative explained variance
axes[1].plot(pcs, cum_var * 100, "o-", color="tab:red")
axes[1].axhline(95, color="gray", linestyle="--", linewidth=1, label="95% threshold")
axes[1].axvline(k_95, color="green", linestyle=":", linewidth=1.5, label=f"k = {k_95}")
axes[1].set_xlabel("Number of components")
axes[1].set_ylabel("Cumulative variance explained (%)")
axes[1].set_title("Cumulative explained variance")
axes[1].set_xticks(pcs); axes[1].set_ylim(0, 102); axes[1].legend(loc="lower right")

plt.tight_layout()
plt.show()

# to show the values of app usage, screen-on time,...........
print("  ")
print("  ")
loadings = pd.DataFrame(eigvecs, index=feature_names,
                        columns=[f"PC{i + 1}" for i in range(len(eigvals))])
print(loadings.round(3))

%store C
%store eigvals
%store eigvecs
print("Saved C, eigvals, eigvecs for Part G.")


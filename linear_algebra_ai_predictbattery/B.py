# Part B
%store -r X_raw y feature_names

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

np.set_printoptions(precision=4, suppress=True)

# ---------------- Design matrix X and target vector y ----------------
X = np.asarray(X_raw, dtype=float)
y = np.asarray(y, dtype=float)
n_rows, p_cols = X.shape
units = {"app_usage_min": "minutes", "screen_on_hours": "hours", "num_apps": "count", "data_usage_mb": "MB"}

# ---------------- DEFINITION ----------------
print("DEFINITION:\n")

print(f"X in R^({n_rows} x {p_cols}): each row = one phone-usage record, each column = one feature")
print(f"y in R^{n_rows}: battery drain in mAh for each record")
for idx, nm in enumerate(feature_names):
    print(f"  column {idx}: {nm} ({units.get(nm, '0/1 device indicator')})")

# ---------------- EVIDENCE ----------------
print("\nEVIDENCE:\n")

rng_b = np.random.default_rng(42)                # same seed and split as Part D
perm_b = rng_b.permutation(n_rows)
n_train = int(0.8 * n_rows)
X_train_b, X_test_b = X[perm_b[:n_train]], X[perm_b[n_train:]]

XtX = X.T @ X
print("X_train shape:", X_train_b.shape)
print("X_test shape: ", X_test_b.shape)
print(f"X^T X shape: {XtX.shape}  (p x p = {p_cols} x {p_cols})")
print("X^T X symmetric?", np.allclose(XtX, XtX.T))

i, j = 0, 1
print(f"(X^T X)[{i},{j}] = {XtX[i, j]:.2f} {units[feature_names[i]]}*{units[feature_names[j]]}")
print(f"  = sum over all {n_rows} records of '{feature_names[i]}' x '{feature_names[j]}'")
print("  Large and positive because both are non-negative and tend to rise together;")
print("  it is an uncentered sum of products, not a correlation.")

# ---------------- REASONING: rank-one update for one new row ----------------
print("\nREASONING: rank-one update:\n")

new_phone = {"app_usage_min": 300, "screen_on_hours": 6, "num_apps": 50, "data_usage_mb": 900}
x_new = np.array([
    (1.0 if nm == "device_iPhone 12" else 0.0) if nm.startswith("device_") else float(new_phone[nm])
    for nm in feature_names])                    # same encoding as the training rows
X_new = np.vstack([X, x_new])                    # stack one new row x^T under X
lhs = X_new.T @ X_new
rhs = XtX + np.outer(x_new, x_new)
print("X_new^T X_new = X^T X + x x^T ?", np.allclose(lhs, rhs))
print("rank(x x^T) =", np.linalg.matrix_rank(np.outer(x_new, x_new)))
print(f"(X^T X)[{i},{j}]: {XtX[i, j]:.2f} -> {lhs[i, j]:.2f}  (added {x_new[i] * x_new[j]:.2f})")

A_inv = np.linalg.inv(XtX)                       # Sherman-Morrison: update the inverse cheaply
A_inv_new = A_inv - (A_inv @ np.outer(x_new, x_new) @ A_inv) / (1 + x_new @ A_inv @ x_new)
print("Sherman-Morrison inverse matches direct inverse?",
      np.allclose(A_inv_new, np.linalg.inv(lhs), rtol=1e-6, atol=1e-12))

%store X
%store XtX
print("Saved X, XtX for Part C.")
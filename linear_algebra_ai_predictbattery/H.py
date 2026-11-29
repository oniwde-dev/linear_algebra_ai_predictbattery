# Part H
%store -r X_train X_test y_train y_test Z_train Z_test

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

np.set_printoptions(precision=4, suppress=True)

# ---------------- Normal equation ----------------
def fit_normal_equation(X, y):
    """
    Ordinary Least Squares via the Normal Equation:
        b = (X^T X)^-1 X^T y
    with an intercept column of ones prepended.
    Falls back to np.linalg.pinv if X^T X is singular.
    """
    X_aug = np.hstack([np.ones((X.shape[0], 1)), X])
    A = X_aug.T @ X_aug
    try:
        beta = np.linalg.solve(A, X_aug.T @ y)
    except np.linalg.LinAlgError:
        beta = np.linalg.pinv(A) @ X_aug.T @ y
    return beta

def predict(X, beta):
    X_aug = np.hstack([np.ones((X.shape[0], 1)), X])
    return X_aug @ beta

# ---------------- Fit Model A (full/transformed feature space) and Model B (PCA eigenbasis) ----------------
beta_full = fit_normal_equation(X_train, y_train)
beta_pca = fit_normal_equation(Z_train, y_train)

y_pred_full = predict(X_test, beta_full)
y_pred_pca = predict(Z_test, beta_pca)

# ---------------- Metrics ----------------
def r2_score(y_true, y_hat):
    ss_res = np.sum((y_true - y_hat) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    return 1 - ss_res / ss_tot

def rmse(y_true, y_hat):
    return np.sqrt(np.mean((y_true - y_hat) ** 2))

for name, y_hat in [("Model A (full)", y_pred_full), ("Model B (PCA)", y_pred_pca)]:
    print(f"{name}: R^2 = {r2_score(y_test, y_hat):.4f}, RMSE = {rmse(y_test, y_hat):.1f} mAh")

# ---------------- Predicted vs. actual ----------------
fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharex=True, sharey=True)
for ax, y_hat, title in zip(axes, [y_pred_full, y_pred_pca], ["Model A (full)", "Model B (PCA)"]):
    ax.scatter(y_test, y_hat, alpha=0.6)
    lims = [min(y_test.min(), y_hat.min()), max(y_test.max(), y_hat.max())]
    ax.plot(lims, lims, "r--")
    ax.set_xlabel("Actual drain (mAh)"); ax.set_ylabel("Predicted drain (mAh)"); ax.set_title(title)
plt.tight_layout()
plt.show()


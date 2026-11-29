# Part E
%store -r X_train X_test y_train y_test

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

np.set_printoptions(precision=4, suppress=True)

# ---------------- X_train^T X_train and its determinant ----------------
XtX_train = X_train.T @ X_train
det_XtX_train = np.linalg.det(XtX_train)
print(f"det(X_train^T X_train) = {det_XtX_train:.4e}")

# ---------------- Condition number (stability check) ----------------
cond_number = np.linalg.cond(XtX_train)
print(f"Condition number = {cond_number:.2f}")

# ---------------- Decision ----------------
if abs(det_XtX_train) > 1e-10 and cond_number < 1e3:
    print("det != 0 and the condition number is small: invertible and numerically stable.")
elif abs(det_XtX_train) > 1e-10:
    print("Invertible, but a large condition number means the inverse may be unstable.")
else:
    print("det ~ 0: singular or nearly singular, so use the pseudo-inverse.")

    %store XtX_train
print("Saved XtX_train for Part F.")


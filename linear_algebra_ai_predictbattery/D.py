# Part D
%store -r X y feature_names rank_X
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

np.set_printoptions(precision=4, suppress=True)

# Step 1: Split the data first
n = X_raw.shape[0]

rng = np.random.default_rng(42)
indices = rng.permutation(n)

n_train = int(0.80 * n)

train_idx = indices[:n_train]
test_idx = indices[n_train:]

# Separate training and testing data
X_train_raw = X_raw[train_idx]
X_test_raw = X_raw[test_idx]

y_train = y[train_idx]
y_test = y[test_idx]

# Step 2: Calculate mean and standard deviation
# using training data only
mu = X_train_raw.mean(axis=0)
sigma = X_train_raw.std(axis=0, ddof=0)

# Avoid division by zero
sigma_safe = np.where(sigma == 0, 1, sigma)

# Step 3: Standardize training data
X_train = (X_train_raw - mu) / sigma_safe

# Step 4: Standardize testing data
# Use the training mean and standard deviation
X_test = (X_test_raw - mu) / sigma_safe

# Step 5: Standardize the complete dataset
# using training statistics (for consistent transformation)
X_transformed = (X_raw - mu) / sigma_safe

print("X_transformed shape:", X_transformed.shape)

print("Before:", X_raw[0])
print("After:", X_transformed[0])

print("Train:", X_train.shape)
print("Test:", X_test.shape)

print("Training mean:", mu)
print("Training standard deviation:", sigma)

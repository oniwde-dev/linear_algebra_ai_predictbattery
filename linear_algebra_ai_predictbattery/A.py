import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

np.set_printoptions(precision=4, suppress=True)

# Problem statement
# Goal: predict battery drain (mAh) from device model, app usage, screen-on time, number of apps, and mobile data usage.
# The dataset from the internet (Kaggle) (100 records)

data = [
    ["Google Pixel 5", 393, 6.4, 67, 1122],
    ["OnePlus 9", 268, 4.7, 42, 994],
    ["Xiaomi Mi 11", 154, 4.0, 32, 322],
    ["Google Pixel 5", 239, 4.8, 56, 871],
    ["iPhone 12", 187, 4.3, 58, 988],
    ["Google Pixel 5", 99, 2.0, 35, 564],
    ["Samsung Galaxy S21", 350, 7.3, 66, 1054],
    ["OnePlus 9", 543, 11.4, 82, 1702],
    ["Samsung Galaxy S21", 340, 7.7, 75, 1053],
    ["iPhone 12", 424, 6.6, 75, 1301],
    ["Google Pixel 5", 53, 1.4, 17, 162],
    ["OnePlus 9", 215, 5.5, 47, 641],
    ["OnePlus 9", 462, 6.2, 65, 1099],
    ["Xiaomi Mi 11", 215, 4.9, 43, 857],
    ["iPhone 12", 189, 5.4, 53, 799],
    ["Google Pixel 5", 503, 10.4, 84, 2025],
    ["OnePlus 9", 132, 3.6, 32, 344],
    ["iPhone 12", 299, 5.8, 41, 985],
    ["Google Pixel 5", 81, 1.4, 16, 297],
    ["iPhone 12", 577, 8.5, 89, 2192],
    ["Samsung Galaxy S21", 93, 2.6, 37, 302],
    ["OnePlus 9", 576, 11.6, 82, 1553],
    ["Samsung Galaxy S21", 423, 6.5, 65, 1372],
    ["Google Pixel 5", 292, 5.6, 46, 949],
    ["OnePlus 9", 216, 4.0, 59, 748],
    ["Samsung Galaxy S21", 91, 3.4, 38, 451],
    ["iPhone 12", 444, 7.6, 77, 1002],
    ["Google Pixel 5", 512, 10.5, 89, 1599],
    ["OnePlus 9", 452, 6.8, 77, 1456],
    ["Samsung Galaxy S21", 412, 6.2, 78, 1384],
    ["Xiaomi Mi 11", 260, 6.0, 44, 889],
    ["Xiaomi Mi 11", 197, 4.6, 59, 957],
    ["Google Pixel 5", 278, 4.7, 55, 917],
    ["Google Pixel 5", 46, 2.0, 14, 105],
    ["Xiaomi Mi 11", 593, 10.2, 81, 1616],
    ["Samsung Galaxy S21", 32, 1.2, 19, 153],
    ["iPhone 12", 122, 3.3, 30, 573],
    ["Samsung Galaxy S21", 522, 11.2, 93, 2328],
    ["OnePlus 9", 473, 6.4, 74, 1400],
    ["Samsung Galaxy S21", 398, 6.2, 77, 1180],
    ["Xiaomi Mi 11", 240, 4.7, 52, 708],
    ["OnePlus 9", 576, 10.1, 83, 2323],
    ["Samsung Galaxy S21", 120, 2.1, 39, 392],
    ["Samsung Galaxy S21", 152, 3.7, 32, 429],
    ["Xiaomi Mi 11", 138, 2.4, 21, 572],
    ["Xiaomi Mi 11", 502, 10.9, 96, 1935],
    ["OnePlus 9", 558, 8.4, 97, 1594],
    ["Samsung Galaxy S21", 138, 3.6, 25, 323],
    ["Google Pixel 5", 580, 8.2, 90, 2262],
    ["OnePlus 9", 589, 8.7, 82, 1997],
    ["Xiaomi Mi 11", 452, 7.4, 61, 1417],
    ["OnePlus 9", 245, 5.9, 52, 885],
    ["Xiaomi Mi 11", 125, 2.7, 28, 393],
    ["Xiaomi Mi 11", 97, 2.2, 38, 375],
    ["Samsung Galaxy S21", 516, 8.7, 83, 2189],
    ["Xiaomi Mi 11", 68, 1.6, 14, 111],
    ["Google Pixel 5", 64, 1.1, 10, 161],
    ["iPhone 12", 539, 8.4, 89, 2415],
    ["OnePlus 9", 428, 7.0, 75, 1144],
    ["OnePlus 9", 325, 7.1, 64, 1053],
    ["Xiaomi Mi 11", 522, 1.9, 85, 1663],
    ["iPhone 12", 309, 7.5, 77, 1553],
    ["Xiaomi Mi 11", 79, 1.9, 14, 128],
    ["Xiaomi Mi 11", 545, 11.5, 87, 1717],
    ["Xiaomi Mi 11", 459, 7.0, 67, 1091],
    ["Samsung Galaxy S21", 225, 4.0, 48, 917],
    ["iPhone 12", 257, 4.5, 57, 912],
    ["iPhone 12", 134, 4.0, 35, 449],
    ["Xiaomi Mi 11", 516, 10.2, 98, 1547],
    ["iPhone 12", 82, 1.7, 16, 284],
    ["Google Pixel 5", 452, 7.2, 64, 1090],
    ["Samsung Galaxy S21", 521, 9.0, 97, 1701],
    ["iPhone 12", 457, 6.3, 66, 1082],
    ["Google Pixel 5", 31, 1.1, 11, 208],
    ["Xiaomi Mi 11", 47, 2.0, 14, 125],
    ["iPhone 12", 229, 5.7, 43, 985],
    ["Xiaomi Mi 11", 34, 2.0, 14, 122],
    ["iPhone 12", 173, 2.5, 29, 301],
    ["Xiaomi Mi 11", 78, 1.8, 17, 138],
    ["Xiaomi Mi 11", 230, 5.7, 52, 989],
    ["Google Pixel 5", 565, 10.6, 99, 1603],
    ["Samsung Galaxy S21", 172, 2.8, 22, 549],
    ["Google Pixel 5", 330, 7.2, 77, 1133],
    ["OnePlus 9", 39, 1.8, 11, 105],
    ["iPhone 12", 223, 4.5, 56, 695],
    ["Xiaomi Mi 11", 404, 7.4, 63, 1352],
    ["Xiaomi Mi 11", 151, 2.4, 25, 392],
    ["Google Pixel 5", 34, 1.5, 11, 276],
    ["Google Pixel 5", 137, 3.3, 31, 348],
    ["Samsung Galaxy S21", 301, 6.2, 75, 1303],
    ["Samsung Galaxy S21", 116, 2.1, 39, 307],
    ["Xiaomi Mi 11", 291, 4.1, 46, 827],
    ["Samsung Galaxy S21", 84, 1.4, 16, 284],
    ["Google Pixel 5", 134, 2.5, 24, 367],
    ["Google Pixel 5", 411, 7.5, 72, 1083],
    ["iPhone 12", 326, 7.2, 73, 1454],
    ["iPhone 12", 550, 9.5, 91, 1946],
    ["Samsung Galaxy S21", 516, 12.0, 82, 1968],
    ["Xiaomi Mi 11", 59, 1.2, 18, 293],
    ["iPhone 12", 225, 5.5, 44, 875],
]

battery_drain = [
    1872, 1331, 761, 1676, 1367,
    940, 1802, 2956, 2138, 1957,
    435, 1690, 2303, 1662, 1754,
    2571, 628, 1431, 558, 2774,
    681, 2803, 2094, 1401, 1711,
    1073, 2372, 2409, 2387, 1899,
    1361, 1660, 1484, 457, 2499,
    580, 755, 2808, 2312, 1851,
    1464, 2447, 720, 993, 837,
    2476, 2447, 889, 2623, 2736,
    2180, 1243, 690, 1101, 2857,
    450, 572, 2796, 2306, 2269,
    2798, 2292, 493, 2911, 1982,
    1420, 1705, 773, 2932, 558,
    1808, 2902, 2347, 585, 476,
    1305, 558, 678, 333, 1254,
    2475, 1035, 2363, 368, 1311,
    2081, 1003, 345, 839, 2053,
    912, 1474, 501, 1125, 2169,
    2243, 2916, 2406, 361, 1526,
]

df = pd.DataFrame(data, columns=["device_model", "app_usage_min", "screen_on_hours", "num_apps", "data_usage_mb"])
assert len(df) == len(battery_drain), f"Row mismatch: {len(df)} rows vs {len(battery_drain)} targets"
target_name = "battery_drain_mah"
df[target_name] = battery_drain

# ---------------- Build X_raw and y ----------------
numeric_features = ["app_usage_min", "screen_on_hours", "num_apps", "data_usage_mb"]

# Device model is categorical, so one-hot encode it.
# drop_first removes Google Pixel 5, which becomes the baseline (all device columns = 0).
device_dummies = pd.get_dummies(df["device_model"], prefix="device", drop_first=True, dtype=float)
X_df = pd.concat([df[numeric_features], device_dummies], axis=1)
feature_names = list(X_df.columns)

X_raw = X_df.to_numpy(dtype=float)
y = df[target_name].to_numpy(dtype=float)

assert X_raw is not None and y is not None, "Load your dataset above before continuing."
n_samples, n_features = X_raw.shape
print(f"n_samples = {n_samples}, n_features = {n_features}")
print(f"feature_names = {feature_names}")

# Quick look at the data
print(df[numeric_features + [target_name]].describe().round(2))
print(df.groupby("device_model")[target_name].agg(records="count", avg_drain_mah="mean").round(0))

fig, axes = plt.subplots(1, len(numeric_features), figsize=(16, 3.5))
for ax, name in zip(axes, numeric_features):
    ax.scatter(df[name], df[target_name], s=10, alpha=0.6)
    ax.set_xlabel(name)
axes[0].set_ylabel(target_name)
plt.tight_layout()
plt.show()

print("\nCorrelation with battery drain:")
for i, name in enumerate(feature_names):
    print(f"  {name:28s} {np.corrcoef(X_raw[:, i], y)[0, 1]:7.3f}")


%store X_raw
%store y
%store feature_names
print("\nSaved X_raw, y, feature_names for Part B.")
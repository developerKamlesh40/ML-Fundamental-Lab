
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# Customer dataset:
# Age, Annual Income, Spending Score

data = np.array([
    [22, 25, 20],
    [25, 28, 25],
    [28, 30, 30],
    [35, 60, 65],
    [38, 65, 70],
    [40, 68, 75],
    [45, 85, 90],
    [48, 90, 95],
    [50, 95, 88],
    [30, 45, 50],
    [32, 50, 55],
    [42, 75, 45]
])

print("Original Shape:", data.shape)

# 1. Standardize the data
scaler = StandardScaler()
scaled_data = scaler.fit_transform(data)

# 2. Create PCA model
pca = PCA(n_components=2)

# 3. Reduce dimensions
reduced_data = pca.fit_transform(scaled_data)

print("\nReduced Data:")
print(reduced_data)

print("\nReduced Shape:", reduced_data.shape)

# 4. Explained variance
print("\nExplained Variance Ratio:")
print(pca.explained_variance_ratio_)

print("\nTotal Variance Retained:")
print(pca.explained_variance_ratio_.sum() * 100, "%")

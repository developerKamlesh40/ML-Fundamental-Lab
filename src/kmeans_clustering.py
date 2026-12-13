
import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# Customer features:
# Age, Annual Income (in thousands), Spending Score (1-100)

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

df = pd.DataFrame(
    data,
    columns=["Age", "Annual Income", "Spending Score"]
)

print("Original Customer Data:")
print(df)

# 1. Scale the features
scaler = StandardScaler()
scaled_data = scaler.fit_transform(data)

# 2. Create K-Means model
kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

# 3. Train the model and assign clusters
df["Cluster"] = kmeans.fit_predict(scaled_data)

print("\nCustomers with Cluster Assignments:")
print(df.sort_values("Cluster"))

# 4. Display cluster centers in original units
centers = scaler.inverse_transform(kmeans.cluster_centers_)

print("\nCluster Centers:")
print(pd.DataFrame(
    centers,
    columns=["Age", "Annual Income", "Spending Score"]
).round(2))

# 5. Predict the cluster of a new customer
new_customer = np.array([[27, 32, 28]])

new_customer_scaled = scaler.transform(new_customer)

prediction = kmeans.predict(new_customer_scaled)

print("\nNew Customer:", new_customer[0])
print("Assigned Cluster:", prediction[0])

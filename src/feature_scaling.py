
import numpy as np
from sklearn.preprocessing import MinMaxScaler, StandardScaler

FEATURE_NAMES = ["Age", "Annual Income"]


def log_section(title: str) -> None:
    print(f"\n{'=' * 50}")
    print(title)
    print("=" * 50)


def log_feature_stats(label: str, values: np.ndarray) -> None:
    formatted = ", ".join(
        f"{name}: {val:.2f}" for name, val in zip(FEATURE_NAMES, values)
    )
    print(f"{label:<20} -> {formatted}")


# Dataset: Age and Annual Income
data = np.array([
    [25, 300000],
    [35, 600000],
    [45, 900000],
])

log_section("1. Original Dataset & Summary Statistics")
print(f"Features: {FEATURE_NAMES}")
print(data)
print()
log_feature_stats("Mean", data.mean(axis=0))
log_feature_stats("Minimum", data.min(axis=0))
log_feature_stats("Maximum", data.max(axis=0))

log_section("2. Manual Min-Max Normalization -> [0, 1]")
minimum = data.min(axis=0)
maximum = data.max(axis=0)
normalized = (data - minimum) / (maximum - minimum)

print("Formula: (x - min) / (max - min)")
print(normalized)

log_section("3. Scikit-Learn MinMaxScaler -> [0, 1]")
min_max_scaler = MinMaxScaler()
normalized_data = min_max_scaler.fit_transform(data)

print("Min-Max Scaled Dataset:")
print(normalized_data)
print()
log_feature_stats("Learned Minimum", min_max_scaler.data_min_)
log_feature_stats("Learned Maximum", min_max_scaler.data_max_)

log_section("4. Scikit-Learn StandardScaler -> (mean=0, std=1)")
std_scaler = StandardScaler()
scaled_data = std_scaler.fit_transform(data)

print("Standardized Dataset:")
print(scaled_data)
print()
log_feature_stats("Learned Mean", std_scaler.mean_)
log_feature_stats("Learned Std Dev", std_scaler.scale_)
log_feature_stats("Resulting Mean", scaled_data.mean(axis=0))
log_feature_stats("Resulting Std Dev", scaled_data.std(axis=0))

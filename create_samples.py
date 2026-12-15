
import pandas as pd
from pathlib import Path

# Load original dataset
df = pd.read_csv("data/creditcard.csv")

# Separate legitimate and fraudulent transactions
normal = df[df["Class"] == 0]
fraud = df[df["Class"] == 1]

# Create output folder
output = Path("data/test_samples")
output.mkdir(parents=True, exist_ok=True)

# Example 1: 10 legitimate transactions
normal_sample = normal.sample(10, random_state=42)
normal_sample.to_csv(
    output / "legitimate_transactions.csv",
    index=False
)

# Example 2: 10 fraudulent transactions
fraud_sample = fraud.sample(10, random_state=42)
fraud_sample.to_csv(
    output / "fraudulent_transactions.csv",
    index=False
)

# Example 3: 15 legitimate + 5 fraudulent
mixed_sample = pd.concat([
    normal.sample(15, random_state=42),
    fraud.sample(5, random_state=42)
])

mixed_sample = mixed_sample.sample(
    frac=1, random_state=42
)

mixed_sample.to_csv(
    output / "mixed_transactions.csv",
    index=False
)

# Example 4: 1000 randomly selected transactions
large_sample = df.sample(1000, random_state=42)

large_sample.to_csv(
    output / "large_batch.csv",
    index=False
)

print("All sample CSV files created successfully!")

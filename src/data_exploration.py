
import pandas as pd

# Load dataset
df = pd.read_csv("data/telco_churn.csv")

print("Original dataset shape:", df.shape)

# Remove duplicate rows
df.drop_duplicates(inplace=True)

# Convert blank TotalCharges to missing values
df["TotalCharges"] = df["TotalCharges"].replace(
    r"^\s*$", pd.NA, regex=True
)

# Convert TotalCharges to numeric
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)

# Remove rows where TotalCharges is missing
df.dropna(subset=["TotalCharges"], inplace=True)

# Reset index
df.reset_index(drop=True, inplace=True)

# Save cleaned dataset
df.to_csv("data/telco_churn_cleaned.csv", index=False)

print("\nDATA CLEANING COMPLETED!")
print("Cleaned dataset shape:", df.shape)
print("\nMissing values:")
print(df.isnull().sum())
print("\nTotalCharges data type:")
print(df["TotalCharges"].dtype)

print("\nCleaned dataset saved successfully!")

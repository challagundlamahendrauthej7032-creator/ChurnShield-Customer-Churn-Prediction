
import pandas as pd
from sklearn.model_selection import train_test_split

# Load cleaned dataset
df = pd.read_csv("data/telco_churn_cleaned.csv")

print("Original shape:", df.shape)

# Remove customer ID (not useful for prediction)
df.drop(columns=["customerID"], inplace=True)

# Convert target column into numbers
# No = 0, Yes = 1
df["Churn"] = df["Churn"].map({
    "No": 0,
    "Yes": 1
})

# Separate features and target
X = df.drop(columns=["Churn"])
y = df["Churn"]

# Split into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Save datasets
train_data = X_train.copy()
train_data["Churn"] = y_train

test_data = X_test.copy()
test_data["Churn"] = y_test

train_data.to_csv("data/train.csv", index=False)
test_data.to_csv("data/test.csv", index=False)

print("\nFEATURE PREPARATION COMPLETED!")
print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)

print("\nTraining target distribution:")
print(y_train.value_counts())

print("\nTesting target distribution:")
print(y_test.value_counts())

print("\nTraining and testing files saved!")

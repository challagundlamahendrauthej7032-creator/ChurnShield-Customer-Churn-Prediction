
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load cleaned dataset
df = pd.read_csv("data/telco_churn_cleaned.csv")

# Calculate churn counts
churn_counts = df["Churn"].value_counts()

print("CUSTOMER CHURN DISTRIBUTION")
print(churn_counts)

print("\nChurn percentages:")
print(df["Churn"].value_counts(normalize=True) * 100)

# Create bar chart
plt.figure(figsize=(8, 5))

sns.countplot(data=df, x="Churn")

plt.title("Customer Churn Distribution")
plt.xlabel("Churn Status")
plt.ylabel("Number of Customers")

plt.tight_layout()

# Save chart
plt.savefig("outputs/churn_distribution.png")

plt.show()

print("\nChart saved in outputs folder!")

# Churn analysis by contract type
print("\nCHURN BY CONTRACT TYPE")

contract_churn = pd.crosstab(
    df["Contract"],
    df["Churn"],
    normalize="index"
) * 100

print(contract_churn.round(2))

# Create visualization
plt.figure(figsize=(9, 5))

sns.countplot(
    data=df,
    x="Contract",
    hue="Churn"
)

plt.title("Customer Churn by Contract Type")
plt.xlabel("Contract Type")
plt.ylabel("Number of Customers")

plt.tight_layout()
plt.savefig("outputs/churn_by_contract.png")
plt.show()

print("\nContract churn chart saved!")

# Analyze customer tenure by churn
print("\nAVERAGE TENURE BY CHURN")

print(df.groupby("Churn")["tenure"].mean().round(2))

# Create box plot
plt.figure(figsize=(8, 5))

sns.boxplot(
    data=df,
    x="Churn",
    y="tenure"
)

plt.title("Customer Tenure vs Churn")
plt.xlabel("Churn Status")
plt.ylabel("Tenure (Months)")

plt.tight_layout()
plt.savefig("outputs/tenure_vs_churn.png")
plt.show()

print("\nTenure chart saved!")

# Analyze monthly charges by churn
print("\nAVERAGE MONTHLY CHARGES BY CHURN")

print(df.groupby("Churn")["MonthlyCharges"].mean().round(2))

# Create box plot
plt.figure(figsize=(8, 5))

sns.boxplot(
    data=df,
    x="Churn",
    y="MonthlyCharges"
)

plt.title("Monthly Charges vs Churn")
plt.xlabel("Churn Status")
plt.ylabel("Monthly Charges")

plt.tight_layout()
plt.savefig("outputs/monthly_charges_vs_churn.png")
plt.show()

print("\nMonthly charges chart saved!")

# Analyze churn by internet service
print("\nCHURN BY INTERNET SERVICE")

internet_churn = pd.crosstab(
    df["InternetService"],
    df["Churn"],
    normalize="index"
) * 100

print(internet_churn.round(2))

# Create visualization
plt.figure(figsize=(9, 5))

sns.countplot(
    data=df,
    x="InternetService",
    hue="Churn"
)

plt.title("Customer Churn by Internet Service")
plt.xlabel("Internet Service")
plt.ylabel("Number of Customers")

plt.tight_layout()
plt.savefig("outputs/churn_by_internet_service.png")
plt.show()

print("\nInternet service chart saved!")

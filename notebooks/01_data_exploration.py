
import pandas as pd

# Load training dataset
df = pd.read_csv("data/train.csv")

# Display first 5 records
print("\nFirst 5 Records:")
print(df.head())

# Dataset shape
print("\nDataset Shape:")
print(df.shape)

# Column information
print("\nDataset Information:")
print(df.info())

# Missing values
print("\nMissing Values:")
print(df.isnull().sum().sort_values(ascending=False).head(20))

# Statistical summary
print("\nStatistical Summary:")
print(df.describe())

# Target variable
print("\nHouse Price Summary:")
print(df["SalePrice"].describe())



import matplotlib.pyplot as plt
import seaborn as sns

# 1. Distribution of house prices
plt.figure(figsize=(10, 5))
sns.histplot(df["SalePrice"], kde=True)
plt.title("Distribution of House Prices")
plt.xlabel("Sale Price")
plt.ylabel("Frequency")
plt.show()

# 2. Relationship between living area and price
plt.figure(figsize=(10, 5))
sns.scatterplot(
    x="GrLivArea",
    y="SalePrice",
    data=df
)
plt.title("Living Area vs House Price")
plt.xlabel("Above Ground Living Area")
plt.ylabel("Sale Price")
plt.show()

# 3. Relationship between overall quality and price
plt.figure(figsize=(10, 5))
sns.boxplot(
    x="OverallQual",
    y="SalePrice",
    data=df
)
plt.title("Overall Quality vs House Price")
plt.xlabel("Overall Quality")
plt.ylabel("Sale Price")
plt.show()


# Correlation analysis

correlation = df.corr(numeric_only=True)

# Correlation with SalePrice
price_corr = correlation["SalePrice"].sort_values(
    ascending=False
)

print("\nCorrelation with House Price:")
print(price_corr)

# Top 10 positively correlated features
top_features = price_corr[1:11]

plt.figure(figsize=(10, 6))
sns.barplot(
    x=top_features.values,
    y=top_features.index
)

plt.title("Top 10 Features Related to House Price")
plt.xlabel("Correlation")
plt.ylabel("Features")
plt.tight_layout()
plt.show()

print("\nTop 15 Correlations with SalePrice:")
print(price_corr.head(15).round(3))

print("\nLowest 10 Correlations with SalePrice:")
print(price_corr.tail(10).round(3))


# Missing value percentage analysis

missing_data = pd.DataFrame({
    "Missing Count": df.isnull().sum(),
    "Missing Percentage": (
        df.isnull().sum() / len(df)
    ) * 100
})

missing_data = missing_data[
    missing_data["Missing Count"] > 0
].sort_values(
    by="Missing Percentage",
    ascending=False
)

print("\nMissing Value Analysis:")
print(missing_data.round(2))

# Visualize missing values
plt.figure(figsize=(12, 7))

sns.barplot(
    x=missing_data["Missing Percentage"],
    y=missing_data.index
)

plt.title("Missing Values Percentage by Feature")
plt.xlabel("Missing Percentage (%)")
plt.ylabel("Features")
plt.tight_layout()
plt.show()


# Inspect missing values in important columns

columns_to_check = [
    "PoolQC",
    "MiscFeature",
    "Alley",
    "Fence",
    "MasVnrType",
    "FireplaceQu",
    "GarageType",
    "BsmtQual",
    "Electrical"
]

for column in columns_to_check:
    print(f"\n--- {column} ---")
    print(df[column].value_counts(dropna=False))


# Verify missing values against related numerical features

print("\n--- Garage Verification ---")
print(df.loc[
    df["GarageType"].isnull(),
    ["GarageCars", "GarageArea", "GarageYrBlt"]
].head(10))

print("\n--- Basement Verification ---")
print(df.loc[
    df["BsmtQual"].isnull(),
    ["TotalBsmtSF", "BsmtFinSF1", "BsmtUnfSF"]
].head(10))

print("\n--- Fireplace Verification ---")
print(df.loc[
    df["FireplaceQu"].isnull(),
    ["Fireplaces"]
].head(10))

print("\n--- Pool Verification ---")
print(df.loc[
    df["PoolQC"].isnull(),
    ["PoolArea"]
].head(10))


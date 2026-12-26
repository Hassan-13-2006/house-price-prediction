
import pandas as pd
import numpy as np

# Load original dataset
df = pd.read_csv("data/train.csv")

print("Original Dataset Shape:", df.shape)

# Columns where missing means feature is absent
missing_as_none = [
    "PoolQC",
    "MiscFeature",
    "Alley",
    "Fence",
    "MasVnrType",
    "FireplaceQu",
    "GarageType",
    "GarageFinish",
    "GarageQual",
    "GarageCond",
    "BsmtQual",
    "BsmtCond",
    "BsmtExposure",
    "BsmtFinType1",
    "BsmtFinType2"
]

# Replace missing categorical values
for column in missing_as_none:
    df[column] = df[column].fillna("None")

# Numerical columns where absence means zero
zero_columns = [
    "MasVnrArea",
    "GarageCars",
    "GarageArea",
    "BsmtFinSF1",
    "BsmtFinSF2",
    "BsmtUnfSF",
    "TotalBsmtSF",
    "BsmtFullBath",
    "BsmtHalfBath",
    "Fireplaces",
    "PoolArea"
]

for column in zero_columns:
    df[column] = df[column].fillna(0)

# Check remaining missing values
print("\nRemaining Missing Values:")
print(df.isnull().sum()[df.isnull().sum() > 0])


# Handle remaining missing values

# 1. LotFrontage: Fill using neighborhood median
df["LotFrontage"] = df.groupby("Neighborhood")[
    "LotFrontage"
].transform(
    lambda x: x.fillna(x.median())
)

# 2. GarageYrBlt: Missing means no garage
df["GarageYrBlt"] = df["GarageYrBlt"].fillna(0)

# 3. Electrical: Fill with most frequent value
df["Electrical"] = df["Electrical"].fillna(
    df["Electrical"].mode()[0]
)

# Check missing values again
print("\nMissing Values After Cleaning:")
print(df.isnull().sum()[df.isnull().sum() > 0])

print("\nFinal Dataset Shape:", df.shape)

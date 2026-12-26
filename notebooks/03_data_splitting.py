
import pandas as pd
from sklearn.model_selection import train_test_split

# Load original dataset
df = pd.read_csv("data/train.csv")

# Separate input features and target
X = df.drop(columns=["SalePrice", "Id"])
y = df["SalePrice"]

# Split dataset into training and validation
X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Display dataset information
print("Original Dataset:", df.shape)

print("\nTraining Features:", X_train.shape)
print("Validation Features:", X_val.shape)

print("\nTraining Target:", y_train.shape)
print("Validation Target:", y_val.shape)

print("\nData splitting completed successfully!")

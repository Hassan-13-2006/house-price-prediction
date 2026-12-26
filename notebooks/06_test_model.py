
import pandas as pd
import joblib

# Load saved model
model = joblib.load("models/house_price_model.pkl")

# Load validation data
df = pd.read_csv("data/train.csv")

X = df.drop(columns=["SalePrice", "Id"])
y = df["SalePrice"]

# Select one house for testing
sample_house = X.iloc[[0]]
actual_price = y.iloc[0]

# Predict house price
predicted_price = model.predict(sample_house)[0]

print("House Price Prediction")
print("----------------------")
print("Actual Price:   $", round(actual_price, 2))
print("Predicted Price: $", round(predicted_price, 2))

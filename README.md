# 🏡 AI House Price Prediction

A Machine Learning web application that predicts house prices using property features such as living area, overall quality, location, number of bedrooms and garage capacity.

The application is built using Python, Scikit-learn and Streamlit.

## 📌 Project Overview

This project uses a Random Forest Regression model to estimate house prices based on historical housing data.

Users can enter property details through an interactive web interface and receive an estimated house price.

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- Joblib

## 📂 Dataset

**Dataset:** Ames Housing Dataset

- 1,460 training records
- 79 input features
- Target variable: `SalePrice`

The dataset contains housing information from Ames, Iowa, USA.

## 🤖 Machine Learning Model

**Algorithm:** Random Forest Regressor

The model uses:
- Median imputation for missing numerical values
- Most-frequent imputation for missing categorical values
- One-Hot Encoding for categorical features

### Model Performance

| Metric | Result |
|---|---:|
| R² Score | 0.8941 |
| MAE | $17,386.11 |
| RMSE | $28,495.23 |

These results are based on a holdout validation dataset.

## ✨ Features

- Interactive house price prediction
- Property quality and condition inputs
- Location selection
- Additional property details
- Prediction summary
- Dynamic prediction history chart
- User-friendly Streamlit interface

## 📁 Project Structure

```text
Project1-House-Price-Prediction/
│
├── data/
│   ├── train.csv
│   ├── test.csv
│   ├── data_description.txt
│   └── sample_submission.csv
│
├── notebooks/
│   ├── 01_data_exploration.py
│   ├── 02_data_preprocessing.py
│   ├── 03_data_splitting.py
│   ├── 04_model_training.py
│   ├── 05_save_model.py
│   └── 06_test_model.py
│
├── models/
│   └── house_price_model.pkl
│
├── app.py
├── main.py
├── requirements.txt
└── README.md
```

## ⚙️ How to Run the Project

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Open the project folder

```bash
cd Project1-House-Price-Prediction
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the environment (Windows)

```bash
venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Streamlit application

```bash
python -m streamlit run app.py
```

## 📸 Application Screenshots

### 1. Application Homepage
![Application Homepage](screenshots/homepage.png)

### 2. Property Input Interface
![Property Input Interface](screenshots/property-input.png)

### 3. House Price Prediction Result
![Prediction Result](screenshots/prediction-result.png)
## ⚠️ Disclaimer

This project is developed for educational purposes.

Predictions are based on the Ames Housing Dataset and should not be treated as real-time property valuations or Bangalore market prices.

## 🌐 Live Application

**Try the application here:**

[🏡 AI House Price Predictor](https://house-price-prediction-metlyk5qsyxdqel6jwbzxy.streamlit.app/)

The application is deployed using Streamlit Community Cloud.

## 👨‍💻 Author

**Khan Mohd Hassan MOhd Saeed**

Machine Learning Project


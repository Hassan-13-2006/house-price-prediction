
import streamlit as st
import pandas as pd
import joblib

# Load trained machine learning model
model = joblib.load("models/house_price_model.pkl")

# Load dataset to get the original feature structure
df = pd.read_csv("data/train.csv")

# Remove target and ID columns
X = df.drop(columns=["SalePrice", "Id"])

# Set website page configuration
st.set_page_config(
    page_title="AI House Price Predictor",
    page_icon="🏡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Website heading
st.title("🏡 AI House Price Predictor")
with st.sidebar:
    st.title("🏡 About Project")

    st.write(
        "This application predicts house prices "
        "using a Machine Learning model."
    )

    st.divider()

    st.subheader("🛠 Technologies")

    st.write("- Python")
    st.write("- Pandas")
    st.write("- Scikit-learn")
    st.write("- Streamlit")

    st.divider()

    st.subheader("🤖 Model Information")

    st.write("Algorithm: Random Forest Regressor")
    st.write("Training Dataset: Ames Housing")
    st.write("R² Score: 0.8941")
    st.write("MAE: $17,386.11")
    st.write("RMSE: $28,495.23")

    st.divider()

    st.caption(
        "Educational project. Predictions are not "
        "professional property valuations."
    )

st.markdown(
    "### Predict property prices using Machine Learning"
)

st.caption(
    "An interactive house price prediction application "
    "built with Python, Scikit-learn and Streamlit."
)

st.divider()


st.header("Enter House Details")
st.subheader("🏠 Basic Property Details")
st.caption("Enter the main details of the property.")
col1, col2, col3 = st.columns(3)


with col1:
    overall_qual = st.slider(
        "Overall Quality",
        min_value=1,
        max_value=10,
        value=5
    )

    living_area = st.number_input(
        "Living Area (sq ft)",
        min_value=300,
        max_value=6000,
        value=1500
    )

with col2:
    garage_cars = st.selectbox(
        "Garage Capacity",
        [0, 1, 2, 3, 4]
    )

    total_rooms = st.number_input(
        "Total Rooms",
        min_value=2,
        max_value=15,
        value=6
    )

with col3:
    year_built = st.number_input(
        "Year Built",
        min_value=1870,
        max_value=2026,
        value=2000
    )

    full_bath = st.selectbox(
        "Full Bathrooms",
        [0, 1, 2, 3, 4]
    )

# Create default values for all 79 features
numerical_defaults = X.select_dtypes(include=["number"]).median()

categorical_defaults = X.select_dtypes(
    include=["object", "str"]
).mode().iloc[0]

# Combine default values
defaults = {
    **numerical_defaults.to_dict(),
    **categorical_defaults.to_dict()
}

# Create input DataFrame
input_data = pd.DataFrame([defaults], columns=X.columns)

st.divider()
st.subheader("📍 Location Details")
st.caption("Select the property's neighborhood.")
# Neighborhood names
neighborhood_names = {
    "Blmngtn": "Bloomington Heights",
    "Blueste": "Bluestem",
    "BrDale": "Briardale",
    "BrkSide": "Brookside",
    "ClearCr": "Clear Creek",
    "CollgCr": "College Creek",
    "Crawfor": "Crawford",
    "Edwards": "Edwards",
    "Gilbert": "Gilbert",
    "IDOTRR": "Iowa DOT and Rail Road",
    "MeadowV": "Meadow Village",
    "Mitchel": "Mitchell",
    "Names": "North Ames",
    "NoRidge": "Northridge",
    "NPkVill": "Northpark Villa",
    "NridgHt": "Northridge Heights",
    "NWAmes": "Northwest Ames",
    "OldTown": "Old Town",
    "SWISU": "South and West of Iowa State University",
    "Sawyer": "Sawyer",
    "SawyerW": "Sawyer West",
    "Somerst": "Somerset",
    "StoneBr": "Stone Brook",
    "Timber": "Timberland",
    "Veenker": "Veenker"
}

neighborhood = st.selectbox(
    "Neighborhood",
    sorted(X["Neighborhood"].dropna().unique()),
    format_func=lambda code: f"{neighborhood_names.get(code, code)} ({code})"
)

st.divider()

st.subheader("📐 Additional Property Details")
st.caption("Provide more information to improve the prediction.")

col4, col5, col6 = st.columns(3)

with col4:
    overall_condition = st.slider(
        "Overall Condition",
        min_value=1,
        max_value=10,
        value=5
    )

with col5:
    first_floor_area = st.number_input(
        "First Floor Area (sq ft)",
        min_value=200,
        max_value=4000,
        value=1000
    )

with col6:
    kitchen_quality = st.selectbox(
        "Kitchen Quality",
        sorted(X["KitchenQual"].dropna().unique())
    )
# More property details
col7, col8 = st.columns(2)

with col7:
    lot_area = st.number_input(
        "Lot Area (sq ft)",
        min_value=500,
        max_value=100000,
        value=8000
    )

    bedrooms = st.selectbox(
        "Bedrooms",
        [1, 2, 3, 4, 5, 6, 7, 8]
    )

with col8:
    basement_area = st.number_input(
        "Basement Area (sq ft)",
        min_value=0,
        max_value=5000,
        value=800
    )

    garage_area = st.number_input(
        "Garage Area (sq ft)",
        min_value=0,
        max_value=1500,
        value=400
    )
# Replace defaults with user-entered values
input_data.loc[0, "OverallQual"] = overall_qual
input_data.loc[0, "GrLivArea"] = living_area
input_data.loc[0, "GarageCars"] = garage_cars
input_data.loc[0, "TotRmsAbvGrd"] = total_rooms
input_data.loc[0, "YearBuilt"] = year_built
input_data.loc[0, "FullBath"] = full_bath
input_data.loc[0, "LotArea"] = lot_area
input_data.loc[0, "BedroomAbvGr"] = bedrooms
input_data.loc[0, "TotalBsmtSF"] = basement_area
input_data.loc[0, "GarageArea"] = garage_area
input_data.loc[0, "Neighborhood"] = neighborhood
input_data.loc[0, "OverallCond"] = overall_condition
input_data.loc[0, "1stFlrSF"] = first_floor_area
input_data.loc[0, "KitchenQual"] = kitchen_quality

# Prediction button
# Store prediction history

if st.button("Predict House Price"):

    predicted_price = model.predict(input_data)[0]
    if "prediction_history" not in st.session_state:
        st.session_state.prediction_history = []
    st.session_state.prediction_history.append({
    "House Type": f"Prediction {len(st.session_state.prediction_history) + 1}",
    "Predicted Price": predicted_price
    })

    st.success("Prediction Completed!")

    st.divider()
    # Prediction Comparison Chart
    st.divider()
    st.subheader("📊 Prediction History")
    
    if st.session_state.prediction_history:
        
        comparison_data = pd.DataFrame(
            st.session_state.prediction_history
            )
        st.bar_chart(
            comparison_data.set_index("House Type")
            )
    else:
        st.info("Make a prediction to see your comparison chart.")
    st.subheader("🏡 Estimated House Price")

    st.metric(
        label="Predicted Property Value",
        value=f"${predicted_price:,.2f}"
    )
    st.subheader("📋 Prediction Summary")

col1, col2 = st.columns(2)

with col1:
    st.write("**Living Area:**", f"{living_area:,} sq ft")
    st.write("**Bedrooms:**", bedrooms)
    st.write("**Bathrooms:**", full_bath)

with col2:
    st.write("**Year Built:**", year_built)
    st.write("**Garage Capacity:**", garage_cars)
    st.write("**Neighborhood:**", neighborhood)

    st.caption(
        "This estimate is based on the Ames Housing dataset "
        "and is not a real-time market valuation."
    )
st.divider()

st.markdown(
    "<center>Built with ❤️ using Python, Machine Learning & Streamlit</center>",
    unsafe_allow_html=True
)

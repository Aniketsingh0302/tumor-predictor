import streamlit as st
import numpy as np
import json

st.set_page_config(
    page_title=" Tumor Predictor Web App",
    page_icon="💉",
    layout="wide",
    initial_sidebar_state="expanded"
)

@st.cache_data # Cache model parameters to avoid reloading on every interaction
def load_model_params():
    with open("model_params.json", "r") as f:
        params = json.load(f)
    mean = np.array(params["mean"])
    std = np.array(params["std"])
    w = np.array(params["w"])
    b = params["b"]
    return mean, std, w, b

mean, std, w, b = load_model_params()

st.write("This app predicts percentage of tumor malignancy.")

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def predict_tumor(x_input):
    x_norm = (x_input - mean) / std
    y_model = np.dot(x_norm, w) + b
    y_pred = sigmoid(y_model)
    return y_pred

# Feature names (must match your training order)
features = [
    'radius_mean','texture_mean','perimeter_mean','area_mean',
    'smoothness_mean','compactness_mean','concave points_mean',
    'symmetry_mean','area_se','area_worst',
    'fractal_dimension_worst','fractal_dimension_mean',
    'concave points_worst','texture_worst','concavity_se'
]
# ---------------------------------------
# Streamlit User Interface
# ---------------------------------------

# Page title and description
st.title("💉 Tumor Predictor Web App")
st.markdown("""
This web app predicts whether a tumor is **benign** or **malignant**  
based on user-entered tumor features.

⚠️ *Disclaimer: For educational use only — not medical advice.*
""")

# Sidebar for user inputs
st.sidebar.write("✅ Sidebar initialized")
st.sidebar.header("🔧 Enter Tumor Features")

# Collect 15 feature values from the user
input_data = []
for f in features:
    value = st.sidebar.number_input(
        f"{f.replace('_', ' ').title()}",
        min_value=0.0,
        step=0.01,
        help=f"Enter the {f.replace('_', ' ')} of the tumor"
    )
    input_data.append(value)

# Predict button
if st.sidebar.button("🔍 Predict"):
    x_input = np.array(input_data)
    y_pred = predict_tumor(x_input)

    st.subheader("📊 Prediction Result:")

    if y_pred >= 0.5:
        st.error(f"🚨 **High Risk:** {y_pred*100:.2f}% chance the tumor is *Malignant*.")
        st.markdown("[Visit National Cancer Helpline (NICPR)](https://www.nicpr.res.in/)")
    else:
        st.success(f"✅ **Low Risk:** {y_pred*100:.2f}% chance the tumor is *Benign*.")
        st.balloons()


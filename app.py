import streamlit as st
import pickle
import numpy as np

pre_model = pickle.load(
    open(
        "models/prepruning_model.pkl",
        "rb"
    )
)

post_model = pickle.load(
    open(
        "models/postpruning_model.pkl",
        "rb"
    )
)

st.set_page_config(
    page_title="Heart Disease Prediction",
    layout="centered"
)

st.title(
    "Heart Disease Prediction using Decision Tree"
)

model_choice = st.selectbox(

    "Choose Decision Tree Type",

    [
        "Pre Pruning",
        "Post Pruning"
    ]
)

age = st.number_input(
    "Age",
    min_value=1,
    max_value=100,
    value=45
)

sex = st.selectbox(
    "Sex",
    ["Male", "Female"]
)

cp = st.slider(
    "Chest Pain Type",
    0,
    3,
    1
)

trestbps = st.number_input(
    "Resting Blood Pressure",
    value=120
)

chol = st.number_input(
    "Cholesterol",
    value=200
)

thalach = st.number_input(
    "Maximum Heart Rate",
    value=150
)

oldpeak = st.number_input(
    "Oldpeak",
    value=1.0
)

ca = st.slider(
    "Number of Major Vessels",
    0,
    4,
    0
)

thal = st.slider(
    "Thalassemia",
    0,
    3,
    1
)

sex = 1 if sex == "Male" else 0

input_data = np.array([[
    age,
    sex,
    cp,
    trestbps,
    chol,
    thalach,
    oldpeak,
    ca,
    thal
]])

if st.button("Predict"):

    if model_choice == "Pre Pruning":

        prediction = pre_model.predict(
            input_data
        )

    else:

        prediction = post_model.predict(
            input_data
        )

    if prediction[0] == 1:

        st.error(
            "High Chance of Heart Disease"
        )

    else:

        st.success(
            "Low Chance of Heart Disease"
        )
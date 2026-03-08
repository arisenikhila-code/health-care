import streamlit as st
import pickle
import numpy as np

# Load saved model
model = pickle.load(open("saved_models/disease_model.sav", "rb"))

st.title("Healthcare Disease Prediction System")

st.write("Select your symptoms")

fever = st.selectbox("Fever", [0,1])
cough = st.selectbox("Cough", [0,1])
headache = st.selectbox("Headache", [0,1])
fatigue = st.selectbox("Fatigue", [0,1])
nausea = st.selectbox("Nausea", [0,1])
vomiting = st.selectbox("Vomiting", [0,1])
body_pain = st.selectbox("Body Pain", [0,1])
runny_nose = st.selectbox("Runny Nose", [0,1])
sore_throat = st.selectbox("Sore Throat", [0,1])
chills = st.selectbox("Chills", [0,1])

if st.button("Predict Disease"):

    input_data = np.array([[fever,cough,headache,fatigue,nausea,vomiting,
                            body_pain,runny_nose,sore_throat,chills]])

    prediction = model.predict(input_data)

    st.success("Predicted Disease: " + prediction[0])

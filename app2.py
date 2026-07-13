import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st
import os
import pickle
print("Current directory:", os.getcwd())


# web app
img = Image.open(r'C:\users\abian\Downloads\Job-Placement-Agency.jpg')
st.image(img,width=650)
st.title("Job Placement Prediciton Model")


model = pickle.load(open("model.pkl", "rb"))

input_text = st.text_input("Enter all features")

if input_text:
    input_list = input_text.split(',')
    np_df = np.asarray(input_list, dtype=float)

    prediction = model.predict(np_df.reshape(1, -1))

    if prediction[0] == 1:
        st.write("This Person Is Placed")
    else:
        st.write("This Person is not Placed")

   
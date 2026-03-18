import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

# Page settings
st.set_page_config(page_title="Fake Profile Detection", layout="wide")

# Header
st.markdown(
"""
<h1 style='text-align:center; background-color:#243746; color:white; padding:10px; border-radius:5px'>
Fake Profile Detection System
</h1>
""",
unsafe_allow_html=True
)

# Sample dataset to train ML model
data = {
    "followers":[800,120,2000,50],
    "following":[120,850,300,900],
    "posts":[150,5,120,2],
    "age":[3,0.2,4,0.1],
    "label":["Genuine","Fake","Genuine","Fake"]
}

df = pd.DataFrame(data)

X = df[["followers","following","posts","age"]]
y = df["label"]

model = RandomForestClassifier()
model.fit(X,y)

# Layout
col1, col2 = st.columns(2)

with col1:
    st.subheader("Profile Analysis")

    username = st.text_input("Username","verified_user456")
    name = st.text_input("Name","John Doe")

    followers = st.number_input("Followers", value=800)
    following = st.number_input("Following", value=120)
    posts = st.number_input("Posts", value=150)
    age = st.number_input("Account Age (years)", value=3.0)

run = st.button("Run Analysis")

with col2:
    st.subheader("Prediction Result")

    if run:

        sample = [[followers,following,posts,age]]
        prediction = model.predict(sample)[0]

        if prediction == "Genuine":

            st.markdown(
            """
            <div style='background-color:#2ecc71;padding:15px;border-radius:5px;color:white;font-size:20px'>
            ✔ Genuine Profile
            </div>
            """,
            unsafe_allow_html=True
            )

            st.write("This account is likely genuine based on the analysis of profile features.")

        else:

            st.markdown(
            """
            <div style='background-color:#e74c3c;padding:15px;border-radius:5px;color:white;font-size:20px'>
            ⚠ Fake Profile Detected!
            </div>
            """,
            unsafe_allow_html=True
            )

            st.write("This account is likely to be fake based on the analysis of profile features.")

st.markdown("---")

# Feature importance section
c1,c2,c3,c4 = st.columns(4)

with c1:
    st.metric("Followers Count",0.30)

with c2:
    st.metric("Following Count",0.25)

with c3:
    st.metric("Account Age",0.20)

with c4:
    st.metric("Posts",0.15)

st.markdown(
"""
<p style='text-align:center'>
Figure: Prototype Interface for Fake Social Profile Detection
</p>
""",
unsafe_allow_html=True
)
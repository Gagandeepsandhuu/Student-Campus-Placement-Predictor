import streamlit as st
import numpy as np
#py -m streamlit run app.py
import pickle
import sklearn as sns


#py -m streamlit run app.py
# Load trained model
model = pickle.load(open("best_placement_model.pkl", "rb"))

st.title(" Campus Placement Predictor")

st.write("Enter student details:")

# Input fields
ssc_marks = st.slider("SSC Marks", 50, 100)
hsc_marks = st.slider("HSC Marks", 50, 100)
degree_marks = st.slider("Degree Marks", 50, 100)
cgpa = st.slider("CGPA", 5.0, 10.0)

coding_skill = st.slider("Coding Skill", 1, 10)
communication = st.slider("Communication Skill", 1, 10)
aptitude_score = st.slider("Aptitude Score", 40, 100)
technical_skill = st.slider("Technical Skill", 1, 10)

internships = st.slider("Internships", 0, 3)
projects = st.slider("Projects", 1, 5)
certifications = st.slider("Certifications", 0, 5)

attendance = st.slider("Attendance (%)", 60, 100)
backlogs = st.slider("Backlogs", 0, 5)

leadership = st.slider("Leadership", 1, 10)
extracurricular = st.slider("Extracurricular", 0, 5)


# Prediction button
if st.button("Predict Placement"):

    input_data = np.array([[
        ssc_marks, hsc_marks, degree_marks, cgpa,
        coding_skill, communication, aptitude_score, technical_skill,
        internships, projects, certifications,
        attendance, backlogs,
        leadership, extracurricular
    ]])

    prediction = model.predict(input_data)

    if prediction[0] == 1:
        st.success(" Student is Likely to be Placed")
    else:
        st.error(" Student is Not Likely to be Placed")
        
import streamlit as st
from groq import Groq
import PyPDF2
import os
import re
from dotenv import load_dotenv

# Load API key from .env file
load_dotenv()
api_key = os.getenv("GROQ_API_KEY")

# Initialize Groq client
client = Groq(api_key=api_key)


# Function to extract text from PDF
def extract_text(file):
    pdf_reader = PyPDF2.PdfReader(file)
    text = ""
    for page in pdf_reader.pages:
        if page.extract_text():
            text += page.extract_text()
    return text


# Function to analyze resume using Groq Llama model
def analyze_resume(resume_text):

    prompt = f"""
    You are an expert ATS (Applicant Tracking System) and resume reviewer.

    Analyze the resume below and provide:

    1. ATS Score out of 100
    2. Strengths
    3. Weaknesses
    4. Missing skills for Generative AI role
    5. Suggestions to improve

    Format exactly like:

    ATS Score: XX/100

    Strengths:
    - point

    Weaknesses:
    - point

    Missing Skills:
    - point

    Suggestions:
    - point

    Resume:
    {resume_text}
    """

    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {"role": "user", "content": prompt}
        ],
        temperature=0.3,
    )

    return response.choices[0].message.content


# Function to extract ATS score number
def extract_score(result):

    match = re.search(r'ATS Score:\s*(\d+)', result)

    if match:
        return int(match.group(1))

    return None


# Streamlit UI
st.title("AI Resume Analyzer with ATS Score")
st.write("Upload your resume and get ATS score and AI feedback")

uploaded_file = st.file_uploader("Upload Resume (PDF)", type="pdf")


if uploaded_file is not None:

    st.success("Resume uploaded successfully")

    resume_text = extract_text(uploaded_file)

    if st.button("Analyze Resume"):

        with st.spinner("Analyzing your resume..."):

            result = analyze_resume(resume_text)

            score = extract_score(result)

            st.success("Analysis Complete")

            if score:
                st.metric("ATS Score", f"{score}/100")

            st.markdown("## Detailed Feedback")
            st.write(result)


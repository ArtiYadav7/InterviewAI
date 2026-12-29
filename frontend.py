import streamlit as st
import requests

st.set_page_config(
    page_title="AI Resume Interview Generator",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 AI Resume Interview Generator")

st.write(
    "Upload your Resume and optionally paste a Job Description."
)
st.caption(
    "Groq processes your extracted resume text and optional job description. "
    "Remove any sensitive details you do not want to share before uploading."
)

# Resume upload
resume_file = st.file_uploader(
    "Upload Resume",
    type=["pdf", "docx"]
)

# JD input
job_description = st.text_area(
    "Paste Job Description (Optional)",
    height=200
)

if st.button("Analyze Resume"):

    if resume_file is None:
        st.error("Please upload a resume.")
    else:

        with st.spinner("Analyzing Resume..."):

            files = {
                "file": (
                    resume_file.name,
                    resume_file,
                    resume_file.type
                )
            }

            data = {
                "job_description": job_description
            }

            response = requests.post(
                "http://127.0.0.1:8000/analyze",
                files=files,
                data=data
            )

            if response.status_code == 200:

                result = response.json()

                st.success("Analysis Complete!")

                # Candidate Profile
                st.subheader("👤 Candidate Profile")

                st.json(
                    result.get(
                        "candidate_profile",
                        {}
                    )
                )

                # Questions
                st.subheader("🎯 Interview Questions")

                questions = result.get(
                    "interview_questions",
                    {}
                )

                st.json(questions)

            else:

                st.error(
                    f"Error: {response.text}"
                )

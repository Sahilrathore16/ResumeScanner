import streamlit as st
import PyPDF2
import pandas as pd
import docx
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="AI Resume Screener", layout="wide")

st.title("🤖 AI Resume Screening Tool")
st.write("Upload resumes and compare with job description")


# ---------------- FILE READING ----------------

def read_pdf(file):
    text = ""
    pdf_reader = PyPDF2.PdfReader(file)
    for page in pdf_reader.pages:
        content = page.extract_text()
        if content:
            text += content
    return text


def read_docx(file):
    text = ""
    doc = docx.Document(file)
    for para in doc.paragraphs:
        text += para.text + "\n"
    return text


def extract_text(file):
    if file.name.endswith(".pdf"):
        return read_pdf(file)
    elif file.name.endswith(".docx"):
        return read_docx(file)
    return ""


# ---------------- AI MATCHING ----------------

def calculate_similarity(jd_text, resume_text):
    documents = [jd_text, resume_text]

    tfidf = TfidfVectorizer(stop_words="english")
    tfidf_matrix = tfidf.fit_transform(documents)

    score = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
    return round(score * 100, 2)


# ---------------- SKILL DETECTION ----------------

SKILLS_DB = [
    "python", "java", "c++", "sql", "machine learning", "deep learning",
    "nlp", "data analysis", "pandas", "numpy", "scikit-learn",
    "tensorflow", "pytorch", "docker", "kubernetes", "aws",
    "rest api", "flask", "django", "git", "linux"
]


def extract_skills(text):
    text_lower = text.lower()
    found = [skill for skill in SKILLS_DB if skill in text_lower]
    return found


# ---------------- UI ----------------

jd = st.text_area("📌 Paste Job Description Here")

uploaded_files = st.file_uploader(
    "Upload Resumes (PDF/DOCX)",
    type=["pdf", "docx"],
    accept_multiple_files=True
)

if uploaded_files and jd.strip():

    jd_skills = extract_skills(jd)
    st.subheader("📋 Job Description Skills")
    st.write(jd_skills if jd_skills else "No known skills detected")

    results_data = []

    for file in uploaded_files:
        resume_text = extract_text(file)

        if resume_text.strip():
            score = calculate_similarity(jd, resume_text)
            resume_skills = extract_skills(resume_text)
            missing = list(set(jd_skills) - set(resume_skills))

            if score > 75:
                label = "Strong"
            elif score > 50:
                label = "Average"
            else:
                label = "Weak"

            results_data.append({
                "Candidate": file.name,
                "Match %": score,
                "Skills Found": ", ".join(resume_skills),
                "Missing Skills": ", ".join(missing),
                "Recommendation": label
            })

    # Create table
    df = pd.DataFrame(results_data)
    df = df.sort_values(by="Match %", ascending=False)

    st.subheader("🏆 Candidate Ranking Table")
    st.dataframe(df, use_container_width=True)

    # Download button
    csv = df.to_csv(index=False).encode("utf-8")

    st.download_button(
        "⬇ Download Report (CSV)",
        csv,
        "candidate_ranking_report.csv",
        "text/csv"
    )


import os
import json
import streamlit as st
from dotenv import load_dotenv
from pypdf import PdfReader
from docx import Document
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

# 1. Load environment variables & initialize Gemini client
load_dotenv()
API_KEY = os.getenv("GEMINI_API_KEY")

st.set_page_config(
    page_title="StudyBot AI",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

if not API_KEY:
    st.error("Missing GEMINI_API_KEY. Please add it to your .env file and restart.")
    st.stop()

client = genai.Client(api_key=API_KEY)
MODEL_ID = "gemini-3.5-flash-lite"

# 2. Pydantic Schemas for Structured Outputs (Flashcards & Quizzes)
class Flashcard(BaseModel):
    front: str = Field(description="Question, term, or concept on the front of the card.")
    back: str = Field(description="Clear, concise answer or definition on the back.")

class FlashcardDeck(BaseModel):
    cards: list[Flashcard]

class QuizQuestion(BaseModel):
    question: str
    options: list[str] = Field(description="Exactly 4 multiple-choice options.")
    correct_index: int = Field(description="0-based index (0 to 3) of the correct option.")
    explanation: str = Field(description="Brief explanation of why the correct answer is right.")

class Quiz(BaseModel):
    questions: list[QuizQuestion]

# 3. Document Text Extraction Helper
def extract_text_from_files(uploaded_files) -> str:
    combined_text = []
    for file in uploaded_files:
        filename = file.name
        ext = filename.split(".")[-1].lower()
        text = ""
        try:
            if ext == "pdf":
                reader = PdfReader(file)
                for page in reader.pages:
                    extracted = page.extract_text()
                    if extracted:
                        text += extracted + "\n"
            elif ext == "docx":
                doc = Document(file)
                text = "\n".join([para.text for para in doc.paragraphs if para.text.strip()])
            elif ext in ["txt", "md", "csv"]:
                text = file.getvalue().decode("utf-8", errors="ignore")
            else:
                st.warning(f"Unsupported file format skipped: {filename}")
                continue

            if text.strip():
                combined_text.append(f"--- SOURCE FILE: {filename} ---\n{text.strip()}")
        except Exception as e:
            st.error(f"Error reading {filename}: {e}")

    return "\n\n".join(combined_text)

# 4. AI Generation Functions
def generate_notes(source_text: str) -> str:
    prompt = (
        "You are an expert academic tutor. Analyze the following study material and create "
        "well-structured, comprehensive study notes. Use clear headings, bullet points, "
        "bold key terms, and a 'Key Takeaways' section at the end.\n\n"
        f"MATERIAL:\n{source_text}"
    )
    response = client.models.generate_content(
        model=MODEL_ID,
        contents=prompt,
    )
    return response.text

def generate_flashcards(source_text: str, count: int = 10) -> list[dict]:
    prompt = (
        f"Create {count} high-yield flashcards covering the most important concepts, "
        "definitions, and facts from the provided study material.\n\n"
        f"MATERIAL:\n{source_text}"
    )
    response = client.models.generate_content(
        model=MODEL_ID,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=FlashcardDeck,
        ),
    )
    data = json.loads(response.text)
    return data["cards"]

def generate_quiz(source_text: str, count: int = 8) -> list[dict]:
    prompt = (
        f"Create a challenging {count}-question multiple-choice quiz based strictly on the "
        "provided study material. Each question must have 4 plausible options.\n\n"
        f"MATERIAL:\n{source_text}"
    )
    response = client.models.generate_content(
        model=MODEL_ID,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=Quiz,
        ),
    )
    data = json.loads(response.text)
    return data["questions"]

def generate_full_guide(source_text: str) -> dict:
    # Combines notes, flashcards, and quiz into one cohesive package
    notes = generate_notes(source_text)
    cards = generate_flashcards(source_text, count=8)
    quiz = generate_quiz(source_text, count=5)
    return {"notes": notes, "cards": cards, "quiz": quiz}

# 5. UI Components for Interactive Modes
def render_flashcards(cards: list[dict], key_prefix: str = "fc"):
    if not cards:
        st.info("No flashcards generated.")
        return

    idx_key = f"{key_prefix}_index"
    flip_key = f"{key_prefix}_flipped"

    if idx_key not in st.session_state:
        st.session_state[idx_key] = 0
    if flip_key not in st.session_state:
        st.session_state[flip_key] = False

    idx = st.session_state[idx_key]
    total = len(cards)
    card = cards[idx]

    st.progress((idx + 1) / total, text=f"Card {idx + 1} of {total}")

    # Card Display Box
    side_label = "ANSWER / DEFINITION" if st.session_state[flip_key] else "TERM / QUESTION"
    content = card["back"] if st.session_state[flip_key] else card["front"]
    bg_color = "#1e293b" if st.session_state[flip_key] else "#0f172a"

    st.markdown(
        f"""
        <div style="background-color: {bg_color}; border: 1px solid #334155; border-radius: 12px;
                    padding: 40px 25px; text-align: center; min-height: 220px;
                    display: flex; flex-direction: column; justify-content: center; margin-bottom: 16px;">
            <span style="font-size: 0.8rem; letter-spacing: 1.5px; color: #94a3b8; margin-bottom: 12px;">
                {side_label}
            </span>
            <div style="font-size: 1.35rem; font-weight: 500; color: #f8fafc;">
                {content}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2, col3 = st.columns([1, 1, 1])
    with col1:
        if st.button("⬅️ Previous", key=f"{key_prefix}_prev", use_container_width=True, disabled=(idx == 0)):
            st.session_state[idx_key] -= 1
            st.session_state[flip_key] = False
            st.rerun()
    with col2:
        if st.button("🔄 Flip Card", key=f"{key_prefix}_flip", type="primary", use_container_width=True):
            st.session_state[flip_key] = not st.session_state[flip_key]
            st.rerun()
    with col3:
        if st.button("Next ➡️", key=f"{key_prefix}_next", use_container_width=True, disabled=(idx == total - 1)):
            st.session_state[idx_key] += 1
            st.session_state[flip_key] = False
            st.rerun()

def render_quiz(questions: list[dict], key_prefix: str = "qz"):
    if not questions:
        st.info("No quiz questions generated.")
        return

    submitted_key = f"{key_prefix}_submitted"
    if submitted_key not in st.session_state:
        st.session_state[submitted_key] = False

    user_answers = {}
    for i, q in enumerate(questions):
        st.markdown(f"**{i + 1}. {q['question']}**")
        choice = st.radio(
            label=f"Select answer for question {i + 1}",
            options=q["options"],
            index=None,
            key=f"{key_prefix}_q_{i}",
            label_visibility="collapsed"
        )
        user_answers[i] = choice
        st.write("")

    col1, col2 = st.columns([1, 4])
    with col1:
        if st.button("Submit Quiz", key=f"{key_prefix}_submit", type="primary"):
            st.session_state[submitted_key] = True
    with col2:
        if st.session_state[submitted_key]:
            if st.button("Reset Quiz", key=f"{key_prefix}_reset"):
                st.session_state[submitted_key] = False
                for i in range(len(questions)):
                    if f"{key_prefix}_q_{i}" in st.session_state:
                        del st.session_state[f"{key_prefix}_q_{i}"]
                st.rerun()

    if st.session_state[submitted_key]:
        st.divider()
        score = 0
        for i, q in enumerate(questions):
            correct_text = q["options"][q["correct_index"]]
            chosen = user_answers[i]
            if chosen == correct_text:
                score += 1
                st.success(f"**Q{i + 1}: Correct!** ({correct_text}) — {q['explanation']}")
            else:
                st.error(f"**Q{i + 1}: Incorrect.** You chose: *{chosen or 'Nothing'}*. Correct answer: **{correct_text}**. — {q['explanation']}")

        pct = int((score / len(questions)) * 100)
        st.subheader(f"Final Score: {score} / {len(questions)} ({pct}%)")

# 6. Main Application Flow
def main():
    st.title("📚 StudyBot AI")
    st.caption("Upload your lecture slides, notes, or readings and choose how you want to study.")

    # Initialize session state variables
    for key in ["source_text", "mode", "generated_data", "chat_history"]:
        if key not in st.session_state:
            st.session_state[key] = None if key != "chat_history" else []

    # Sidebar: File Upload & Controls
    with st.sidebar:
        st.header("1. Upload Materials")
        uploaded_files = st.file_uploader(
            "Accepted formats: PDF, DOCX, TXT, MD",
            type=["pdf", "docx", "txt", "md"],
            accept_multiple_files=True
        )

        if uploaded_files:
            if st.button("Process Files", type="primary", use_container_width=True):
                with st.spinner("Reading your files..."):
                    extracted = extract_text_from_files(uploaded_files)
                    if extracted:
                        st.session_state.source_text = extracted
                        st.session_state.mode = None
                        st.session_state.generated_data = None
                        st.session_state.chat_history = []
                        st.success(f"Loaded {len(uploaded_files)} file(s) ({len(extracted):,} characters).")
                    else:
                        st.error("Could not extract any readable text from the uploaded files.")

        if st.session_state.source_text:
            st.divider()
            st.header("2. Study Options")
            st.write("What would you like to generate?")

            if st.button("📝 Structured Notes", use_container_width=True):
                st.session_state.mode = "notes"
                with st.spinner("Writing structured notes..."):
                    st.session_state.generated_data = generate_notes(st.session_state.source_text)

            if st.button("🗂️ Flashcards", use_container_width=True):
                st.session_state.mode = "flashcards"
                st.session_state["fc_index"] = 0
                st.session_state["fc_flipped"] = False
                with st.spinner("Creating flashcards..."):
                    st.session_state.generated_data = generate_flashcards(st.session_state.source_text)

            if st.button("❓ Practice Quiz", use_container_width=True):
                st.session_state.mode = "quiz"
                st.session_state["qz_submitted"] = False
                with st.spinner("Building practice quiz..."):
                    st.session_state.generated_data = generate_quiz(st.session_state.source_text)

            if st.button("🎓 Full Interactive Study Guide", use_container_width=True):
                st.session_state.mode = "guide"
                st.session_state["guide_fc_index"] = 0
                st.session_state["guide_fc_flipped"] = False
                st.session_state["guide_qz_submitted"] = False
                with st.spinner("Assembling full interactive study guide (Notes + Flashcards + Quiz)..."):
                    st.session_state.generated_data = generate_full_guide(st.session_state.source_text)

    # Main Workspace
    if not st.session_state.source_text:
        st.info("👈 Start by uploading one or more study files in the sidebar and clicking **Process Files**.")
        return

    if not st.session_state.mode:
        st.success("✅ Files processed! StudyBot is ready.")
        st.subheader("How would you like to study today?")
        st.write("Choose an option from the left sidebar—or pick directly below:")

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            if st.button("📝 Notes", use_container_width=True):
                st.session_state.mode = "notes"
                with st.spinner("Generating notes..."):
                    st.session_state.generated_data = generate_notes(st.session_state.source_text)
                st.rerun()
        with c2:
            if st.button("🗂️ Flashcards", use_container_width=True):
                st.session_state.mode = "flashcards"
                with st.spinner("Generating flashcards..."):
                    st.session_state.generated_data = generate_flashcards(st.session_state.source_text)
                st.rerun()
        with c3:
            if st.button("❓ Quiz", use_container_width=True):
                st.session_state.mode = "quiz"
                with st.spinner("Generating quiz..."):
                    st.session_state.generated_data = generate_quiz(st.session_state.source_text)
                st.rerun()
        with c4:
            if st.button("🎓 Full Study Guide", use_container_width=True):
                st.session_state.mode = "guide"
                with st.spinner("Building full study guide..."):
                    st.session_state.generated_data = generate_full_guide(st.session_state.source_text)
                st.rerun()
        return

    # Render Selected Output Mode
    mode = st.session_state.mode
    data = st.session_state.generated_data

    if mode == "notes":
        st.header("📝 Study Notes")
        st.download_button("⬇️ Download Notes (.md)", data=data, file_name="study_notes.md", mime="text/markdown")
        st.markdown(data)

    elif mode == "flashcards":
        st.header("🗂️ Interactive Flashcards")
        render_flashcards(data, key_prefix="fc")

    elif mode == "quiz":
        st.header("❓ Practice Quiz")
        render_quiz(data, key_prefix="qz")

    elif mode == "guide":
        st.header("🎓 Full Interactive Study Guide")
        tab_notes, tab_cards, tab_quiz, tab_tutor = st.tabs([
            "📝 Summary Notes",
            "🗂️ Flashcards",
            "❓ Self-Test Quiz",
            "💬 Ask Your Notes"
        ])

        with tab_notes:
            st.download_button(
                "⬇️ Download Notes (.md)",
                data=data["notes"],
                file_name="full_study_guide_notes.md",
                mime="text/markdown"
            )
            st.markdown(data["notes"])

        with tab_cards:
            render_flashcards(data["cards"], key_prefix="guide_fc")

        with tab_quiz:
            render_quiz(data["quiz"], key_prefix="guide_qz")

        with tab_tutor:
            st.subheader("Ask a question about your uploaded files")
            for msg in st.session_state.chat_history:
                with st.chat_message(msg["role"]):
                    st.markdown(msg["content"])

            if user_q := st.chat_input("Ask for an explanation, example, or clarification..."):
                st.session_state.chat_history.append({"role": "user", "content": user_q})
                with st.chat_message("user"):
                    st.markdown(user_q)

                with st.chat_message("assistant"):
                    with st.spinner("Thinking..."):
                        tutor_prompt = (
                            "Answer the student's question accurately using the provided study material. "
                            "Keep the explanation clear and encouraging.\n\n"
                            f"MATERIAL:\n{st.session_state.source_text}\n\n"
                            f"STUDENT QUESTION: {user_q}"
                        )
                        reply = client.models.generate_content(model=MODEL_ID, contents=tutor_prompt).text
                        st.markdown(reply)
                        st.session_state.chat_history.append({"role": "assistant", "content": reply})

if __name__ == "__main__":
    main()
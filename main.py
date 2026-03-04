import os
from dotenv import load_dotenv
import google.generativeai as genai

# Path to the enhanced physics dataset
DATASET_PATH = r"C:\Users\thada\OneDrive\Desktop\saferside\enhanced_physics_dataset.csv"
# Add Streamlit for UI
import streamlit as st

# Load .env file if present
load_dotenv()

# Get API key
API_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
if not API_KEY:
    raise RuntimeError("Please set GEMINI_API_KEY in your environment or .env file")

# Configure Gemini
genai.configure(api_key=API_KEY)

# Load Gemini model
model = genai.GenerativeModel("gemini-1.5-flash")  # use gemini-1.5-flash if you prefer speed


def ask_gemini(prompt: str, max_tokens: int = 500) -> str:
    """Send a prompt to Gemini and return text output."""
    try:
        response = model.generate_content(prompt, generation_config={"max_output_tokens": max_tokens})
        return response.text
    except Exception as e:
        return f"[Gemini API error]: {e}"


def build_teacher_prompt(topic: str) -> str:
    """Prompt for teaching a new physics topic."""
    return (
        f"You are a friendly, patient physics teacher. Teach the student the topic: '{topic}'.\n\n"
        "Return the response in the following structured way (plain text):\n"
        "1) SHORT EXPLANATION: A step-by-step, easy-to-follow explanation (use numbered steps).\n"
        "2) WORKED EXAMPLE: One short worked example related to the topic, with numbers and final answer.\n"
        "3) QUICK CHECK (2 items): Provide exactly 2 short quick-check questions (label them Q1 and Q2) with "
        "the correct answers hidden under 'ANSWERS' section at the end. Keep questions short.\n"
        "4) FOLLOW-UPS: List 3 short follow-up questions the student might ask to probe understanding.\n\n"
        "After the structured content, provide an ultra-short SUMMARY (1 sentence) and an encouragement "
        "line inviting the student to ask clarifying questions.\n\n"
        "Keep each numbered step concise. Avoid long paragraphs. Use plain text only.\n"
)

def build_followup_prompt(transcript: str, question: str) -> str:
    """Prompt for follow-up answers using context."""
    return (
        "You are a friendly physics teacher. Use the previous conversation context (transcript) to answer "
        "the follow-up question. Keep the answer short and simple, step-by-step if needed, and relate it to "
        "the original topic.\n\n"
        f"TRANSCRIPT:\n{transcript}\n\n"
        f"STUDENT QUESTION: {question}\n\n"
        "Answer clearly in 3-6 lines. If the question is ambiguous, ask one clarifying question.\n"
    )


def main():

    st.set_page_config(page_title="Physics Teacher", page_icon="🎓")
    st.title("🎓 Physics Teacher")
    st.write("Ask any physics question or topic. The AI will teach, explain, and quiz you interactively!")

    if "transcript" not in st.session_state:
        st.session_state.transcript = ""
    if "first_topic_done" not in st.session_state:
        st.session_state.first_topic_done = False

    with st.form(key="chat_form"):
        user_input = st.text_input("You:", "", key="user_input")
        submit = st.form_submit_button("Send")

    if submit and user_input.strip():
        if not st.session_state.first_topic_done:
            # First topic teaching
            topic = user_input.strip()
            prompt = build_teacher_prompt(topic)
            answer = ask_gemini(prompt)
            st.session_state.transcript += f"Student asked about {topic}\nTeacher explained:\n{answer}\n"
            st.session_state.first_topic_done = True
            st.session_state.last_answer = answer
            st.rerun()
        else:
            # Follow-up questions
            prompt = build_followup_prompt(st.session_state.transcript, user_input.strip())
            answer = ask_gemini(prompt)
            st.session_state.transcript += f"Student follow-up: {user_input.strip()}\nTeacher: {answer}\n"
            st.session_state.last_answer = answer
            st.rerun()

    # Show a warning if not running with 'streamlit run'
    if not st.runtime.exists():
        st.warning("Please run this app using 'streamlit run main.py' in your terminal for full functionality.")

    # Display chat history
    if st.session_state.first_topic_done:
        st.subheader("Chat History")
        for line in st.session_state.transcript.strip().split("\n"):
            if line.startswith("Student"):
                st.markdown(f"**{line}**")
            elif line.startswith("Teacher"):
                st.markdown(f"> {line}")
            else:
                st.write(line)
        if "last_answer" in st.session_state:
            st.subheader("Latest Teacher Response")
            st.write(st.session_state.last_answer)

    st.info("Type a new question or follow-up and press Send.")


if __name__ == "__main__":
    main()
    
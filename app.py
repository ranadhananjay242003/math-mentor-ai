import streamlit as st
import os
import json
from PIL import Image
from dotenv import load_dotenv

# Import our custom modules
from src.rag import initialize_knowledge_base, retrieve_context
from src.memory import save_to_memory, retrieve_similar_problems
from src.agents import ocr_agent, orchestrator_agent, process_audio_agent # Updated imports

load_dotenv()

# Page Config
st.set_page_config(page_title="MathMentor AI", layout="wide")
st.title("🧮 Reliable Multimodal Math Mentor")

# Sidebar for Setup
with st.sidebar:
    st.header("Debug / Settings")
    if st.button("Initialize Knowledge Base"):
        initialize_knowledge_base()
        st.success("RAG Knowledge Base Loaded!")
    
    st.divider()
    st.info("Models:\n- OCR: Google Gemini 1.5 Flash\n- Logic: Llama-3 (Groq)")

# 1. INPUT SECTION
st.header("1. Input Your Problem")
input_method = st.radio("Choose Input:", ["Text", "Image Upload", "Audio (Beta)"])

# We use session state to hold the text so it doesn't disappear
if 'final_problem_text' not in st.session_state:
    st.session_state['final_problem_text'] = ""

if input_method == "Text":
    st.session_state['final_problem_text'] = st.text_area("Type your math question here:", value=st.session_state['final_problem_text'])

elif input_method == "Image Upload":
    img_file = st.file_uploader("Upload Problem", type=["png", "jpg", "jpeg"])
    
    if img_file:
        image = Image.open(img_file)
        st.image(image, caption="Uploaded Image", width=400)
        
        # MANDATORY STEP: OCR Extraction
        if st.button("🔍 Extract Text (Gemini Vision)"):
            with st.spinner("Extracting text from image..."):
                extracted_text = ocr_agent(image)
                # Save extraction to session state
                st.session_state['extracted_text_preview'] = extracted_text
                # Also set it as the final text default
                st.session_state['final_problem_text'] = extracted_text
                st.rerun()

    # Show the "Edit" box if we just extracted text

    if 'extracted_text_preview' in st.session_state:
        st.subheader("2. Verify Extraction (Mandatory)")
        st.caption("You can edit the text below if the OCR made a mistake.")
        st.session_state['final_problem_text'] = st.text_area(
            "Extracted Problem:", 
            value=st.session_state['final_problem_text'],
            height=150
        )

elif input_method == "Audio (Beta)":
    st.info("🎙️ Speak your problem clearly. Gemini will transcribe math symbols.")
    
    # Try experimental audio input if available, else fallback
    audio_value = st.audio_input("Record Voice")
    
    if audio_value:
        st.audio(audio_value)
        if st.button("🔉 Process Audio"):
            with st.spinner("Listening and Transcribing..."):
                extracted_text = process_audio_agent(audio_value)
                st.session_state['extracted_text_preview'] = extracted_text
                st.session_state['final_problem_text'] = extracted_text
                st.rerun()

    # Reuse the same verification block
    if 'extracted_text_preview' in st.session_state:
        st.subheader("2. Verify Transcription")
        st.session_state['final_problem_text'] = st.text_area(
            "Transcribed Problem:", 
            value=st.session_state['final_problem_text'],
            height=150
        )

# 3. SOLVE SECTION
if st.button("🚀 Solve Problem") and st.session_state['final_problem_text']:
    
    problem_text = st.session_state['final_problem_text']
    
    # --- Step 1: Memory Check ---
    with st.status("Checking Memory...", expanded=False):
        similar = retrieve_similar_problems(problem_text)
        st.write(f"Memory Insight: {similar}")

    # --- Step 2: RAG Retrieval ---
    with st.status("Retrieving Knowledge Base...", expanded=True):
        context = retrieve_context(problem_text)
        st.info("📚 Knowledge Base Context:")
        st.write(context)
    st.session_state['last_context'] = context


    # --- Step 3: AI Solving (Groq) ---
    status_box = st.status("AI Agents Working (Llama-3)...", expanded=True)
    
    try:
        # Call the Orchestrator with TEXT only (since we already did OCR)
        result_json = orchestrator_agent(problem_text, context=context)
        
        # HITL Trigger Logic
        hitl_triggered = False
        if result_json.get('confidence', 1.0) < 0.7 or result_json.get('verification') == "ERROR":
            hitl_triggered = True
            
        status_box.update(label="✅ Solved!" if not hitl_triggered else "⚠️ Review Required", 
                         state="complete" if not hitl_triggered else "error", 
                         expanded=hitl_triggered)


        # --- Display Results ---
        col1, col2 = st.columns([1, 1])

        with col1:
            st.subheader("🕵️ Multi-Agent Trace")
            for step in result_json.get('trace', []):
                st.write(f"🔹 **{step['agent']}**: {step['task']}")
            
            with st.expander("Structured Data (Parser Output)", expanded=False):
                st.json(result_json.get('parsed_data'))
            
            st.subheader("📊 Confidence & Verification")
            conf = result_json.get('confidence', 0)
            st.metric("Confidence Score", f"{int(conf*100)}%")
            
            if result_json.get('verification') == "VERIFIED":
                st.success(f"✅ VERIFIED: {result_json.get('verifier_feedback')}")
            else:
                st.error(f"❌ ERROR: {result_json.get('verifier_feedback')}")

        with col2:
            st.subheader("🎓 Solution")
            st.write(result_json.get('solution'))
            st.divider()
            st.markdown(f"**Teacher's Note:** {result_json.get('explanation')}")


        # --- Feedback Loop (HITL Section 7) ---
        st.divider()
        st.subheader("📑 Human-In-The-Loop (HITL) & Learning")
        
        if hitl_triggered:
            st.warning("🤖 AI is unsure about this result. Please review carefully.")
            
        f_col1, f_col2 = st.columns(2)
        
        with f_col1:
            if st.button("✅ Approve & Save to Memory"):
                save_to_memory(problem_text, result_json.get('solution'))
                st.success("Solution approved! Pattern saved as learning signal.")
        
        with f_col2:
            st.button("❌ Reject Solution")

        st.info("💡 **Manual Correction**: If the answer is wrong, provide the correct one below to help the AI learn.")
        correction = st.text_area("Correct Solution / Feedback:", placeholder="Type the correct steps or final answer here...")
        if st.button("💾 Save Correction"):
            if correction:
                save_to_memory(problem_text, correction)
                st.toast("Correction saved to memory for future improvement!")
            else:
                st.error("Please enter a correction first.")

    except Exception as e:
        st.error(f"Error during solving: {str(e)}")
        st.exception(e)


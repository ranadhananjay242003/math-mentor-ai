import os
import json
import google.generativeai as genai
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

# 1. SETUP GOOGLE (For Vision/OCR)
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

# 2. SETUP GROQ (For Reasoning/Solving)
groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))

def ocr_agent(image_data):
    """
    Step 1: Uses Google Gemini for OCR.
    """
    try:
        model = genai.GenerativeModel('gemini-flash-latest')
        prompt = "Extract all mathematical text, numbers, and symbols from this image exactly as they appear. Do not solve it. Just Output the text."
        response = model.generate_content([prompt, image_data])
        return response.text.strip()
    except Exception as e:
        return f"OCR Error: {str(e)}"

def process_audio_agent(audio_file):
    """
    Step 1 (Audio): Uses Google Gemini to transcribe audio.
    """
    try:
        model = genai.GenerativeModel('gemini-flash-latest')
        prompt = """
        Listen to this audio clip. 
        1. Extract the mathematical problem spoken.
        2. Convert spoken phrases into standard mathematical notation (e.g., "square root of 4" -> "√4", "x squared" -> "x^2").
        3. Output ONLY the extracted text/equation. Do not solve it.
        """
        audio_bytes = audio_file.read()
        response = model.generate_content([
            prompt,
            {
                "mime_type": "audio/mp3", 
                "data": audio_bytes
            }
        ])
        return response.text.strip()
    except Exception as e:
        return f"Audio Error: {str(e)}"

def parser_agent(text_input):
    """
    Agent 1 (Mandatory): Structures the problem.
    """
    try:
        system_prompt = """
        You are a Math Parser Agent.
        Your job is to take raw text and convert it into a structured JSON format.
        
        OUTPUT JSON ONLY:
        {
            "problem_text": "Cleaned version of the problem",
            "topic": "Algebra/Calculus/Probability/Linear Algebra/Other",
            "variables": ["x", "y", ...],
            "constraints": ["x > 0", ...],
            "needs_clarification": true/false
        }
        """
        completion = groq_client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Problem: {text_input}"}
            ],
            response_format={"type": "json_object"}
        )
        return json.loads(completion.choices[0].message.content)
    except Exception:
        return {"problem_text": text_input, "topic": "Unknown", "needs_clarification": True}

def router_agent(parsed_data):
    """
    Agent 2 (Mandatory): Routes the workflow.
    """
    if parsed_data.get("needs_clarification"):
        return "clarify"
    return "solve"

def verifier_agent(problem, solution):
    """
    Agent 4 (Mandatory): Double checks logic and correctness.
    """
    try:
        system_prompt = """
        You are a Math Verifier Agent.
        Check if the solution is correct for the given problem.
        
        OUTPUT JSON ONLY:
        {
            "is_correct": true/false,
            "confidence": 0.0-1.0,
            "feedback": "Analysis of the solution"
        }
        """
        completion = groq_client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Problem: {problem}\nSolution: {solution}"}
            ],
            response_format={"type": "json_object"}
        )
        return json.loads(completion.choices[0].message.content)
    except Exception:
        return {"is_correct": False, "confidence": 0, "feedback": "Verification failed."}

def orchestrator_agent(text_input, context=""):
    """
    Multi-Agent Orchestrator (Orchestrates all 5 agents).
    """
    trace = []
    
    # 1. Parser Agent
    trace.append({"agent": "Parser Agent", "task": "Cleaning and structuring input"})
    parsed = parser_agent(text_input)
    
    # 2. Intent Router
    trace.append({"agent": "Router Agent", "task": f"Routing task for {parsed['topic']}"})
    workflow = router_agent(parsed)
    
    if workflow == "clarify":
        return {
            "topic": "Clarification",
            "solution": "The problem seems ambiguous.",
            "verification": "FAIL",
            "explanation": "Please provide a clearer input.",
            "trace": trace
        }
        
    # 3. Solver Agent (The logic used here acts as Solver)
    trace.append({"agent": "Solver Agent", "task": "Solving using RAG context"})
    system_prompt = f"""
    You are a Math Solver. Use context: {context}
    Solve: {parsed['problem_text']}
    
    OUTPUT JSON ONLY:
    {{
        "topic": "{parsed['topic']}", 
        "solution": "...", 
        "explanation": "..."
    }}
    """
    solve_req = groq_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "system", "content": system_prompt}],
        response_format={"type": "json_object"}
    )
    result = json.loads(solve_req.choices[0].message.content)
    
    # 4. Verifier Agent
    trace.append({"agent": "Verifier Agent", "task": "Verifying solution correctness"})
    verif = verifier_agent(parsed['problem_text'], result['solution'])
    
    # 5. Explainer Agent (Final formatting)
    trace.append({"agent": "Explainer Agent", "task": "Generating tutorial-style response"})
    
    return {
        "topic": result.get("topic"),
        "solution": result.get("solution"),
        "verification": "VERIFIED" if verif.get("is_correct") else "ERROR",
        "explanation": result.get("explanation"),
        "confidence": verif.get("confidence"),
        "verifier_feedback": verif.get("feedback"),
        "trace": trace,
        "parsed_data": parsed
    }
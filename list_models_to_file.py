import google.generativeai as genai
import os
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("GOOGLE_API_KEY")
genai.configure(api_key=api_key)

try:
    with open("models.txt", "w", encoding="utf-8") as f:
        f.write("Models found:\n")
        count = 0
        for m in genai.list_models():
            if 'generateContent' in m.supported_generation_methods:
                f.write(f"{m.name}\n")
                count += 1
        if count == 0:
            f.write("No models found.\n")
except Exception as e:
    with open("models.txt", "w", encoding="utf-8") as f:
        f.write(f"Error: {e}\n")

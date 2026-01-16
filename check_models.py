import google.generativeai as genai
import os
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("GOOGLE_API_KEY")
genai.configure(api_key=api_key)

print(f"🔑 Testing Key: {api_key[:5]}...{api_key[-4:]}")
print("📡 Connecting to Google to list available models...")

try:
    count = 0
    for m in genai.list_models():
        if 'generateContent' in m.supported_generation_methods:
            print(f"✅ FOUND: {m.name}")
            count += 1
    
    if count == 0:
        print("❌ No text-generation models found for this key. You might need to enable the API in Google Cloud Console.")
        
except Exception as e:
    print(f"❌ Error: {e}")
import google.generativeai as genai
import os
from PIL import Image
from dotenv import load_dotenv

load_dotenv()
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

def test_custom_model(model_name):
    print(f"Testing model: {model_name}")
    try:
        model = genai.GenerativeModel(model_name)
        image = Image.new('RGB', (100, 100), color = 'red')
        prompt = "Extract text."
        response = model.generate_content([prompt, image])
        print(f"Success! Response: {response.text}")
        return True
    except Exception as e:
        print(f"Failed: {e}")
        return False

if __name__ == "__main__":
    if test_custom_model('gemini-flash-latest'):
        print("Recommended: gemini-flash-latest")
    elif test_custom_model('gemini-2.0-flash-lite-preview-02-05'):
         print("Recommended: gemini-2.0-flash-lite-preview-02-05")
    else:
        print("Current model gemini-2.0-flash might be quota limited. No alternatives worked.")

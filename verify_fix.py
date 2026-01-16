import sys
import os
from PIL import Image

sys.path.append(os.getcwd())

from src.agents import ocr_agent

def verify_fix():
    print("Verifying ocr_agent with updated model...")
    image = Image.new('RGB', (100, 100), color = 'blue')
    
    try:
        result = ocr_agent(image)
        # We expect a result like "The image is blank..." or similar, not an error.
        print("\nOCR Agent Result:", result)
        
        if "OCR Error" in result:
             print("\n❌ Verification Failed: Error returned.")
        else:
             print("\n✅ Verification Passed: No error returned.")
             
    except Exception as e:
        print(f"\n❌ Verification Failed: Exception {e}")

if __name__ == "__main__":
    verify_fix()

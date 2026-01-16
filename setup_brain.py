from chromadb.utils.embedding_functions import onnx_mini_lm_l6_v2

print("🧠 Starting download of the Embedding Model (approx 80MB)...")
print("Please wait. Do not close this window.")

# This forces the download to happen now
ef = onnx_mini_lm_l6_v2.ONNXMiniLM_L6_V2()
ef._download_model_if_not_exists()

print("✅ Download complete! You can delete this file now.")
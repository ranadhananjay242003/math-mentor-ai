import os
import chromadb

# Setup simple local vector store
# formatting the path for Windows compatibility
DB_DIR = os.path.join(os.getcwd(), "chroma_db")

# This sets up the database client
client = chromadb.PersistentClient(path=DB_DIR)

def initialize_knowledge_base():
    """Ingests the text file into the vector DB"""
    # Create collection (uses default free embedding model automatically)
    collection = client.get_or_create_collection(name="math_knowledge")
    
    # Read our manual text file
    file_path = os.path.join("data", "math_formulas.txt")
    
    # Check if data exists
    if os.path.exists(file_path):
        with open(file_path, "r") as f:
            text = f.read()
            
        # Split text by lines to create "chunks"
        documents = [line for line in text.split("\n") if line.strip() != ""]
        ids = [f"doc_{i}" for i in range(len(documents))]
        
        # Only add if empty to avoid duplicates
        if collection.count() == 0:
            collection.add(documents=documents, ids=ids)
            print("Knowledge Base Loaded!")
    
    return collection

def retrieve_context(query, n_results=3):
    collection = client.get_or_create_collection(name="math_knowledge")
    results = collection.query(query_texts=[query], n_results=n_results)
    
    # Safety check: if no documents found, return empty string
    if not results['documents'] or not results['documents'][0]:
        return "No specific context found."
        
    # Join the results into a single string
    return "\n".join(results['documents'][0])
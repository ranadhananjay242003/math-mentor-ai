import chromadb
import os

# Create a separate collection for "Solved Problems"
DB_DIR = os.path.join(os.getcwd(), "chroma_memory")
client = chromadb.PersistentClient(path=DB_DIR)
memory_collection = client.get_or_create_collection(name="solved_history")

def save_to_memory(problem, solution):
    """Saves a verified Q&A pair to memory"""
    # Create a unique ID based on existing count
    count = memory_collection.count()
    memory_collection.add(
        documents=[f"Problem: {problem}\nSolution: {solution}"],
        metadatas=[{"type": "learned_pattern"}],
        ids=[f"learned_{count}"]
    )
    return True

def retrieve_similar_problems(current_problem):
    """Checks if we have solved something similar before"""
    if memory_collection.count() == 0:
        return "No past patterns found."
    
    results = memory_collection.query(
        query_texts=[current_problem],
        n_results=1
    )
    if results['documents'][0]:
        return results['documents'][0][0] # Return the text of the similar problem
    return "No past patterns found."
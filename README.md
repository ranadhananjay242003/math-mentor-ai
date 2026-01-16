# 🧮 Reliable Multimodal Math Mentor

An end-to-end AI application that reliably solves JEE-style math problems using a Multi-Agent architecture, RAG (Retrieval Augmented Generation), and Human-in-the-Loop (HITL) verification.

## 🏗️ Architecture

This system uses a **5-Agent Workflow** to ensure accuracy over speed.

```mermaid
graph TD
    User[User Input: Text/Image/Audio] --> Parser[🤖 Parser Agent]
    Parser --> Router{Router Agent}
    Router --> RAG[(📚 RAG Knowledge Base)]
    RAG --> Solver[🤖 Solver Agent]
    Solver --> Verifier[🕵️ Verifier Agent]
    Verifier -- "Confident" --> Explainer[👨‍🏫 Explainer Agent]
    Verifier -- "Unsure" --> HITL[👤 Human-in-the-Loop]
    HITL --> Explainer
    Explainer --> UI[Streamlit UI]
"""
llmm.py - creates the language model.
"""

from langchain_ollama import ChatOllama
from Shared_Tool import OLLAMA_URL      # the URL stays in the shared file

def create_llm():
    return ChatOllama(
        model="qwen3:0.6b",    # small local Ollama model
        base_url=OLLAMA_URL,   # where Ollama is running
        temperature=0.2,       # low = focused, less random answers
        num_predict=1024,      # maximum length of each answer
    )

# Quick test:  python llmm.py
if __name__ == "__main__":
    print(create_llm().invoke("Hello, introduce yourself.").content)

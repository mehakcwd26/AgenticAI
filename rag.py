"""
Rag.py - builds 250 synthetic maintenance records and a FAISS search index.
"""

import random
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings
from Shared_Tool import OLLAMA_URL, EMBED_MODEL

random.seed(1)  # same data every run

# (equipment, problem, cause, fix, typical cost $, typical hours, urgency)
TYPES = [
    ("AC", "not cooling", "dirty filter", "clean or replace filter", 50, 1, "Low"),
    ("AC", "leaking water", "blocked drain line", "clear the drain line", 80, 2, "Low"),
    ("AC", "loud noise", "worn fan motor", "replace fan motor", 300, 4, "Medium"),
    ("AC", "not turning on", "faulty capacitor", "replace capacitor", 150, 2, "Medium"),
    ("Generator", "not starting", "dead battery", "replace battery", 200, 2, "High"),
    ("Generator", "overheating", "low coolant", "refill coolant, check radiator", 400, 4, "High"),
    ("Generator", "black smoke", "clogged air filter", "replace air filter", 120, 2, "Medium"),
    ("Generator", "fuel leak", "cracked fuel line", "replace fuel line", 500, 5, "Critical"),
    ("Elevator", "stuck between floors", "control system fault", "call certified technician", 1200, 6, "Critical"),
    ("Elevator", "doors not closing", "dirty door track", "clean track, realign sensor", 150, 2, "Medium"),
    ("Elevator", "jerky movement", "worn drive belt", "replace drive belt", 900, 5, "High"),
    ("Elevator", "slow to arrive", "motor drive wear", "service motor drive", 700, 4, "Medium"),
    ("Water pump", "no water pressure", "blocked intake", "clear the intake", 100, 2, "Medium"),
    ("Water pump", "not working", "burnt motor", "rewind or replace motor", 600, 5, "High"),
    ("Water pump", "leaking", "worn seal", "replace seal", 120, 2, "Medium"),
    ("Projector", "no image", "failed lamp", "replace lamp", 90, 1, "Low"),
    ("Projector", "overheating", "dusty vents", "clean vents and fan", 40, 1, "Low"),
    ("Lighting", "flickering", "loose wiring", "tighten wiring", 30, 1, "Low"),
    ("Lighting", "whole block off", "tripped breaker", "reset breaker, check load", 60, 1, "High"),
    ("Lighting", "buzzing", "failing ballast", "replace ballast", 70, 1, "Low"),
]
PLACES = ["Library", "Science Block", "Hostel A", "Admin Building", "Cafeteria",
          "Lab 2", "Sports Hall", "Auditorium", "Main Gate", "Workshop"]

# Make 250 records: pick a type, add a place and a little random cost/time change
documents = []
for _ in range(250):
    eq, prob, cause, fix, cost, hrs, urg = random.choice(TYPES)
    cost = round(cost * random.uniform(0.8, 1.2))
    hrs = round(hrs * random.uniform(0.8, 1.2), 1)
    text = (f"{eq} in {random.choice(PLACES)}: {prob}. Cause: {cause}. "
            f"Fix: {fix}. Cost: ${cost}. Time: {hrs} h. Urgency: {urg}.")
    documents.append(Document(page_content=text,
                              metadata={"cost": cost, "hours": hrs, "urgency": urg}))

# Build the FAISS vector database (semantic search)
embeddings = OllamaEmbeddings(model=EMBED_MODEL, base_url=OLLAMA_URL)
vector_store = FAISS.from_documents(documents, embeddings)

def search_cases(complaint, k=5):
    """Return the k most similar past records."""
    return vector_store.similarity_search(complaint, k=k)

if __name__ == "__main__":      # quick test: python Rag.py
    for d in search_cases("AC is not cooling"):
        print(d.page_content)

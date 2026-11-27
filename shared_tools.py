"""
Shared_Tool.py - settings (URL), helper tools and the log, shared by all files.
"""

import csv
from collections import Counter

# ---------- Shared settings ----------
OLLAMA_URL = "http://localhost:11434"   # <- change the URL here only
EMBED_MODEL = "nomic-embed-text"        # embedding model for search

# ---------- Tool 1: find similar past cases ----------
def find_similar_cases(complaint):
    from Rag import search_cases        # imported here to avoid a circular import
    return search_cases(complaint)      # list of matching past records

# ---------- Tool 2: estimate cost, time, urgency from those cases ----------
def estimate(cases):
    costs = [c.metadata["cost"] for c in cases]
    hours = [c.metadata["hours"] for c in cases]
    urgency = Counter(c.metadata["urgency"] for c in cases).most_common(1)[0][0]
    return {
        "cost": round(sum(costs) / len(costs)),
        "hours": round(sum(hours) / len(hours), 1),
        "urgency": urgency,
    }

# ---------- Tool 3: log every complaint (shown on the dashboard) ----------
LOG = []   # rows: [complaint, urgency, cost, hours]

def log_case(complaint, est):
    row = [complaint, est["urgency"], f"${est['cost']}", f"{est['hours']} h"]
    LOG.append(row)
    with open("maintenance_log.csv", "a", newline="") as f:   # also save to a file
        csv.writer(f).writerow(row)

"""
Agent.py - LangGraph pipeline (retrieval -> diagnosis -> recommendation)
plus a Gradio dashboard.  Run with:  python Agent.py
"""

import re
from typing import TypedDict
import gradio as gr
from langgraph.graph import StateGraph, START, END
from langchain_core.messages import SystemMessage, HumanMessage

from llmm import create_llm
from Shared_Tool import find_similar_cases, estimate, log_case, LOG
from System_Prompt import DIAGNOSIS_PROMPT, RECOMMENDATION_PROMPT

llm = create_llm()

# The "state" is the notebook that is passed from agent to agent
class State(TypedDict):
    complaint: str
    cases: list        # similar past records
    estimate: dict     # cost, hours, urgency
    diagnosis: str
    recommendation: str

def ask(system_prompt, text):
    """Send a prompt to the LLM and remove any <think> text."""
    reply = llm.invoke([SystemMessage(system_prompt), HumanMessage(text)]).content
    return re.sub(r"<think>.*?</think>", "", reply, flags=re.DOTALL).strip()

# ---------- Agent 1: Retrieval ----------
def retrieval_agent(state):
    cases = find_similar_cases(state["complaint"])
    return {"cases": cases, "estimate": estimate(cases)}

# ---------- Agent 2: Diagnosis ----------
def diagnosis_agent(state):
    past = "\n".join(c.page_content for c in state["cases"])
    text = f"New complaint: {state['complaint']}\n\nSimilar past cases:\n{past}"
    return {"diagnosis": ask(DIAGNOSIS_PROMPT, text)}

# ---------- Agent 3: Recommendation ----------
def recommendation_agent(state):
    e = state["estimate"]
    text = (f"Complaint: {state['complaint']}\n\nDiagnosis:\n{state['diagnosis']}\n\n"
            f"Estimated cost: ${e['cost']}\nEstimated time: {e['hours']} hours\n"
            f"Urgency: {e['urgency']}")
    return {"recommendation": ask(RECOMMENDATION_PROMPT, text)}

# ---------- Connect the agents in order ----------
graph = StateGraph(State)
graph.add_node("retrieval", retrieval_agent)
graph.add_node("diagnosis", diagnosis_agent)
graph.add_node("recommendation", recommendation_agent)
graph.add_edge(START, "retrieval")
graph.add_edge("retrieval", "diagnosis")
graph.add_edge("diagnosis", "recommendation")
graph.add_edge("recommendation", END)
app = graph.compile()

# ---------- Dashboard function ----------
RANK = {"Critical": 0, "High": 1, "Medium": 2, "Low": 3}

def run(complaints):
    # One complaint per line -> handles several at once
    lines = [c.strip() for c in complaints.split("\n") if c.strip()]
    if not lines:
        return "Please enter at least one complaint.", LOG
    try:
        results = [app.invoke({"complaint": c}) for c in lines]
    except Exception as error:
        return f"Error: {error}\nIs Ollama running?", LOG

    # Most urgent first
    results.sort(key=lambda r: RANK[r["estimate"]["urgency"]])
    report = ""
    for r in results:
        log_case(r["complaint"], r["estimate"])
        past = "\n".join("- " + c.page_content for c in r["cases"])
        report += (f"## {r['complaint']}  [{r['estimate']['urgency']}]\n"
                   f"**Similar past cases**\n{past}\n\n"
                   f"**Diagnosis**\n{r['diagnosis']}\n\n"
                   f"**Recommendation**\n{r['recommendation']}\n\n---\n")
    return report, LOG

# ---------- Web page ----------
with gr.Blocks(title="Campus Maintenance Decision-Support Agent") as demo:
    gr.Markdown("# Campus Maintenance Decision-Support Agent\n"
                "Type one complaint per line. Most urgent is shown first.")
    box = gr.Textbox(label="Complaints", lines=4,
                     placeholder="The AC in Room 101 is not cooling.\nThe lift is stuck between floors.")
    button = gr.Button("Analyze", variant="primary")
    report = gr.Markdown()
    table = gr.Dataframe(headers=["Complaint", "Urgency", "Est. cost", "Est. time"],
                         label="Maintenance log", value=LOG)
    button.click(run, box, [report, table])

if __name__ == "__main__":
    demo.launch()

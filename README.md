@'
# Campus Maintenance Decision-Support Agent

A multi-agent system (LangGraph) that retrieves similar past maintenance cases,
diagnoses a new equipment complaint and recommends a fix with cost, time and urgency.

## Run it
1. pip install -r requirements.txt
2. ollama pull qwen3:0.6b
3. ollama pull nomic-embed-text
4. python Agent.py

## Files
- Agent.py: LangGraph pipeline and Gradio dashboard
- Rag.py: 250 synthetic records and FAISS search
- Shared_Tool.py: URL, tools and log
- llmm.py: language model
- System_Prompt.py: agent instructions
'@ | Set-Content -Encoding UTF8 README.md

# CPG Trade Promotion Planning — Case Study 1

End-to-end solution and Streamlit prototype for **Case Study 1: CPG Trade Promotion Planning** (`Deterministic ROI + Rules + HiGHS MILP`, `LightGBM + Log-Log Ridge ML`, `Text-Only GenAI + RAG`, and `Orchestrator-Worker Agentic AI`).

## Repository Contents

| Path | Description |
|---|---|
| `app.py` | Streamlit UI supporting **Built-in Demo Data** and **Upload Real Data** (CSV/JSON/PPTX/MD) |
| `agents_mini.py` | Orchestrator + read-only agents, hybrid RAG, traceability check, 3-round veto loop, signed idempotent write-back |
| `simulate_case_study_1.py` | Standalone ML + MILP modeling & rolling-origin backtest script |
| `generate_prototype_data.py` | Generates the 7 prototype inputs under `prototype_data/` (incl. retailer PDFs & `.pptx` deck) |
| `prototype_data/` | Sample inputs matching the case study (POS, shipments, promos, competitor prices, holidays, PDFs, slides/notes) |
| `Case_Study_1_Final_Solution_Report.pdf` | Final 5-page solution report |
| `case_study_1_solution.md` | Markdown source of the final solution report |
| `.env.example` | Optional Hugging Face API token template (no secrets committed) |
| `requirements.txt` | Python dependencies |

## Quick Start

```bash
pip install -r requirements.txt
streamlit run app.py
```

### Optional: Enable Hugging Face LLM (`agents_mini.py`)
Copy `.env.example` to `.env` and add `HUGGINGFACEHUB_API_TOKEN`. Without a token, the app runs fully locally using deterministic template fallbacks.

### Regenerate Prototype Data / Run Standalone Model Script
```bash
python generate_prototype_data.py
python simulate_case_study_1.py
```

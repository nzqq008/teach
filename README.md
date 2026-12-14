# ApexTutor — Next-Generation Cognitive-Graph Personalized Teaching Agent

ApexTutor is a full-stack agentic tutoring system engineered to surpass **DeepTutor** (`HKUDS/DeepTutor`, arXiv:2604.26962) across all **10 official TutorBench dimensions**:

- **Solve (5 metrics)**: `SF` (Source Faithfulness), `PER` (Personalization), `APP` (Applicability), `VID` (Vividness), `LD` (Logical Depth)
- **Practice (5 metrics)**: `FIT` (Fitness), `GND` (Groundedness), `DIV` (Diversity), `ANS` (Answer Quality), `CC` (Cross Concept)

## Why ApexTutor Outperforms DeepTutor

| Capability | DeepTutor (arXiv:2604.26962) | ApexTutor | Target Metrics |
|---|---|---|---|
| Knowledge Grounding | Plain chunk RAG | **2-Hop CPEG** (Concept-Prerequisite Evidence Graph) + deterministic `[doc#S#]` Citation Auditor | `SF`, `GND`, `LD`, `CC` |
| Learner Modeling | 3-level flat Trace Forest | **Cognitive Twin Engine**: BKT + FSRS decay + IRT-2PL ZPD frontier + causal prerequisite bottleneck detector + importance-weighted episodic consolidation | `PER`, `FIT` |
| Calculation Reliability | LLM-only reasoning | **AST-Guarded Python/SymPy Verification Sandbox** | `SF`, `LD`, `ANS` |
| Pedagogical Synthesis | Standard step-by-step prose | 5-part structured synthesis (Targeted Diagnosis, Tailored Analogy + Contrast Table, Causal Derivation, Decision Checklist, Socratic Micro-Checkpoint) + **Closed-Loop Rubric Critic Revision** | `VID`, `APP`, `LD`, `PER` |
| Adaptive Practice | Single-concept MCQ | **Anti-Repetition Diversity Controller** (Bloom × 6 Formats × Unused Concept Pairs) + **1/2-Hop Cross-Concept Bridge Planner** + **Blind-Solver Verification** + misconception-mapped distractor diagnostics | `FIT`, `GND`, `DIV`, `ANS`, `CC` |

## Quick Start

1. Copy `.env.example` to `.env` and fill in your LLM API key (supports OpenAI, OpenRouter, Gemini, Anthropic, DeepSeek, DashScope, Ollama/vLLM, or `mock` mode).
2. Run `./start.ps1` (or start backend & frontend separately):
   - Backend: `cd backend && .\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000`
   - Frontend: `cd frontend && npm run dev`
3. Open `http://127.0.0.1:5173`.

## Running with HKUDS/DeepTutor Official GitHub `eval` Branch

ApexTutor exposes a drop-in adapter in `backend/app/eval/official_deeptutor_adapter.py` and HTTP endpoints:
- `POST /api/official-eval/solve`
- `POST /api/official-eval/practice`

Or import directly inside `HKUDS/DeepTutor` (`eval` branch):
```python
from app.config import config_manager
from app.llm.client import UnifiedLLMClient
from app.eval.official_deeptutor_adapter import ApexTutorOfficialAdapter

adapter = ApexTutorOfficialAdapter(UnifiedLLMClient(config_manager.config.llm))
result = await adapter.answer_turn(
    session_id="tb_case_001",
    reference_text=source_doc_text,
    question=student_question,
    domain="Sciences",
    persona=student_persona_dict,
    history=dialogue_history,
)
```

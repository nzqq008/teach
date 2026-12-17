# ApexTutor

**ApexTutor** is a full-stack, diagnosis- and verification-driven AI calculus tutoring system.

Instead of acting as an answer-first copilot that accepts verbal "I got it" or hinted steps as mastery, ApexTutor pairs an autonomous conversational **Teaching Agent** with an explicit, **evidence-driven student cognitive model** and an authoritative **Calculus Prerequisite DAG** (12 chapters, 70+ knowledge components, 50+ classic misconceptions).

## Core Features

- **Assistance-Aware Evidence Modeling & Anti-Illusion Verification**
  - Strictly distinguishes **unassisted independent performance**, **hinted/scaffolded steps**, and **verbal self-reports** ("I understand").
  - Teacher explanations, hinted answers, and verbal self-reports never inflate mastery—topics remain **Pending Independent Verification** across turns and topic switches.
  - A knowledge component is marked **Independently Mastered** only after **2 consecutive unassisted correct performances** (single-concept check followed by a DAG-adjacent transfer check) with no unresolved active misconceptions.
- **Misconception Diagnosis & Adaptive Teaching**
  - Tracks 50+ classic calculus misconceptions alongside open-world dynamic error patterns discovered during dialogue.
  - Diagnoses whether an error stems from a conceptual misconception (remediated with targeted counterexamples), a weak prerequisite (backtracked via the DAG), or a slip.
  - Detects repeated stalled explanations (`explain_count >= 2`) and prompts the tutor to switch representations (e.g., interactive function plots, numerical counterexamples, step-by-step decomposition).
- **Student-Led Dialogue with Silent DAG Guidance**
  - Stays focused on the learner's current question without forcing rigid lesson menus.
  - Once a topic is independently mastered, uses the calculus prerequisite DAG as a silent reference to naturally suggest the next ZPD-ready topic in conversation.
  - Automatically persists and carries over the learner's cognitive record across sessions.
- **In-Dialogue Micro-Exercises & SymPy Verification**
  - Seamlessly attaches targeted micro-exercises in the conversation stream and feeds objective answers back into both the cognitive record and teaching context.
  - Uses an AST-guarded Python/SymPy sandbox for objective mathematical verification.
- **Clean, Distraction-Free Learning Interface**
  - Full-height split workspace: LaTeX + function-plot conversational tutor on the left, transparent read-only learning diagnosis & mastery record on the right.

## Architecture

```mermaid
flowchart LR
    S[Student Utterance] --> A[Assistance-Aware Evidence Extractor]
    A --> B[Structured Evidence Ledger & Misconception Tracker]
    B --> C[Cognitive Diagnosis & Prerequisite DAG Context]
    C --> T[Autonomous Calculus Teaching Agent]
    T --> D[Post-Teaching Verification Gate & Session Persistence]
    D -. cross-session continuity .-> B
```

## Tech Stack

- **Backend**: Python 3.12, FastAPI, Pydantic, SymPy, OpenAI-compatible Async LLM Client (supports OpenAI, DeepSeek, Gemini, Anthropic, OpenRouter, DashScope, Ollama/vLLM, and offline `mock` mode)
- **Frontend**: React 18, TypeScript, Vite, Tailwind CSS, KaTeX, Recharts

## Quick Start

### 1. Configure Environment

Copy `.env.example` to `.env` and fill in your LLM provider settings (or leave empty to try offline demo mode):

```bash
cp .env.example .env
```

### 2. One-Click Launch (Windows)

Double-click `start.bat` or run in terminal:

```powershell
.\start.bat
```

This starts both the backend (`http://127.0.0.1:8000`) and frontend (`http://127.0.0.1:5173`) and opens the app in your browser. Press `Q` or `Ctrl+C` in the terminal to stop both services.

### 3. Manual Launch

**Backend**
```bash
cd backend
python -m venv .venv
# Windows: .\.venv\Scripts\activate  |  macOS/Linux: source .venv/bin/activate
pip install -e .
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

**Frontend**
```bash
cd frontend
npm install
npm run dev
```

Open `http://127.0.0.1:5173`.

## Project Structure

```text
├── backend/
│   ├── app/
│   │   ├── api/            # FastAPI routes & SSE streaming endpoints
│   │   ├── agents/         # Autonomous CalculusTeacherAgent & MicroExerciseAgent
│   │   ├── memory/         # Evidence-gated cognitive model & cross-session persistence
│   │   ├── tools/          # AST-guarded SymPy math verification sandbox
│   │   ├── curriculum/     # Calculus knowledge graph (DAG), misconceptions & teaching materials
│   │   └── llm/            # Unified multi-provider async LLM client & offline mock
│   └── tests/              # Automated backend test suite (pytest)
├── frontend/
│   └── src/
│       ├── components/     # Classroom chat, cognitive record sidebar, markdown/LaTeX/plot renderer, settings
│       ├── api.ts          # Backend API & SSE stream client
│       └── types.ts        # Shared TypeScript interfaces
├── start.bat               # Windows one-click launcher
└── start.ps1               # PowerShell startup script
```

## Running Tests

```bash
# Backend tests
backend/.venv/Scripts/pytest backend/tests/test_calculus_twin.py -v

# Frontend typecheck & production build
cd frontend && npm run build
```

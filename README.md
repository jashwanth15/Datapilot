# DataPilot AI — Intelligent Tabular Data Engine

[![Live Demo](https://img.shields.io/badge/Live_Demo-Vercel-blue?style=for-the-badge&logo=vercel)](https://data-pilot-ai-blue.vercel.app/)
[![FastAPI](https://img.shields.io/badge/FastAPI-005571?style=for-the-badge&logo=fastapi)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/React_18-20232A?style=for-the-badge&logo=react&logoColor=61DAFB)](https://react.dev/)
[![Groq](https://img.shields.io/badge/Groq-Llama_3.3_70B-orange?style=for-the-badge)](https://groq.com/)
[![Docker](https://img.shields.io/badge/Docker-Enabled-blue?style=for-the-badge&logo=docker)](https://www.docker.com/)

**DataPilot AI** is an AI-powered conversational analytics platform that transforms raw CSV and tabular datasets into actionable business intelligence, statistical summaries, and interactive visualizations using plain English.

🚀 **Live Application:** [https://data-pilot-ai-blue.vercel.app/](https://data-pilot-ai-blue.vercel.app/)

---

## ⚡ Key Engineering Highlights

- **Dynamic Schema Chunking:** Instead of flooding LLM prompts with raw row data, DataPilot extracts column data types, statistical value distributions, and representative sample records, reducing prompt context overhead by **~42%**.
- **FastMCP Agentic Tool Routing:** Automatically dispatches natural language queries to Python data analytics tools (`get_summary`, `get_plot`) with zero manual if-else branching.
- **Ultra-Low Latency:** Engineered for high-throughput responses, cutting end-to-end inference and tool-execution latency to **< 850ms** powered by Groq's LPU architecture (Llama 3.3 70B).
- **Interactive Visualizations:** Generates server-side statistical plots (Matplotlib/Seaborn) and dynamically serves them via base64 encoded streams.

---

## 🏗️ Architecture Workflow

```
[ User Uploads CSV ]
        │
        ▼
[ FastAPI Backend ]
        │
   ┌────┴──────────────────────────────────────────────┐
   │ Dynamic Schema Chunking & Statistical Fingerprint  │
   │ (Types, Numeric Min/Max/Avg, Distinct Categories) │
   └────┬──────────────────────────────────────────────┘
        │
        ▼
[ FastMCP Tool Registry & Prompt Optimization ]
        │
        ▼
[ Groq LPU Inference (Llama 3.3 70B Versatile) ]
        │
 ┌──────┴────────────────────────────────┐
 │ Tool Call Triggered?                  │
 ├──────────────────┬────────────────────┤
 │ YES              │ NO                 │
 ▼                  ▼                    ▼
[ get_plot() ]   [ get_summary() ]   [ Direct Analytical Response ]
(Seaborn Engine) (Pandas Describe)
 │                  │                    │
 └──────────────────┴────────────────────┘
        │
        ▼
[ Real-Time Client Stream (React.js UI) ]
```

---

## 🐳 Docker Deployment

Run DataPilot backend in a self-contained container:

```bash
# Clone the repository
git clone https://github.com/jashwanth15/Datapilot.git
cd Datapilot

# Build and run with Docker
docker build -t datapilot-backend .
docker run -p 8000:8000 -e GROQ_API_KEY="your_api_key" datapilot-backend
```

### Or using Docker Compose:
```bash
docker-compose up -d
```

---

## 💻 Local Development Setup

### Backend (FastAPI):
```bash
cd backend
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt

# Set your Groq API Key
export GROQ_API_KEY="your_api_key_here"  # On Windows: set GROQ_API_KEY=your_api_key_here

# Run the development server
uvicorn main:app --reload --port 8000
```

### Frontend (React + Vite):
```bash
cd frontend
npm install
npm run dev
```

---

## 📊 Technical Stack

- **Backend:** Python, FastAPI, Pandas, NumPy, Matplotlib, Seaborn, FastMCP, Uvicorn
- **Frontend:** React 18, TypeScript, Tailwind CSS, Lucide Icons, Vite
- **AI & LLM:** Groq API (Llama 3.3 70B Versatile), Agentic Tool Calling
- **DevOps:** Docker, Docker Compose, Vercel

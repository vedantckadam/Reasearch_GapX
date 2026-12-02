# ResearchGap-X 🔬
### AI-Assisted Research Gap Analyzer

ResearchGap-X is an AI-assisted research analysis platform designed to help researchers explore existing scientific literature, identify emerging research themes, analyze relationships between topics, and discover potential research gaps.

The system combines scholarly paper retrieval, Natural Language Processing (NLP), topic modeling, latent-dimension analysis, temporal analysis, and Retrieval-Augmented Generation (RAG) to support evidence-based research exploration.

> **Note:** ResearchGap-X identifies potential research gaps based on the available literature and analytical signals. Its findings require human review and independent validation before being treated as novel research contributions.

## 🚀 Key Features

- **Scholarly Literature Retrieval:** Retrieve relevant research papers using scholarly sources such as OpenAlex and Semantic Scholar.
- **Literature Exploration:** Explore collected papers and their metadata.
- **Topic Modeling:** Use Latent Dirichlet Allocation (LDA) to discover recurring themes in research literature.
- **Topic Intersection Analysis:** Examine relationships and overlaps between research topics.
- **Latent-Dimension Analysis:** Apply Singular Value Decomposition (SVD) and eigenvalue-based analysis to investigate underlying patterns in the literature.
- **Temporal Analysis:** Explore how research topics and their relationships change over time.
- **Research Gap Explorer:** Rank potential research gaps using analytical signals such as topic rarity and intersections.
- **Evidence-Grounded Explanations:** Use retrieval-augmented generation and an LLM layer to produce explanations supported by retrieved evidence.
- **Interactive Dashboard:** Explore research topics, literature, analytical results, and candidate gaps through a web interface.
- **REST API:** Use the FastAPI backend to access supported analysis and retrieval functionality.

## 🏗️ System Architecture

```text
                 Researcher
                     |
                     v
          Next.js Frontend
          Research Dashboard
                     |
                 REST API
                     |
                     v
             FastAPI Backend
                     |
        +------------+------------+
        |            |            |
        v            v            v
   Paper Search   NLP / LDA    Gap Engine
        |            |            |
        v            v            v
 OpenAlex /       Topic       Candidate Gap
 Semantic        Analysis      Scoring
 Scholar
                     |
          +----------+----------+
          |                     |
          v                     v
    SVD / Eigen           Temporal Analysis
    Analysis
          |
          v
    Evidence Retrieval
          |
          v
     RAG + LLM Layer
          |
          v
  Research Gap Explanations
```

The frontend communicates with the backend through HTTP API requests. The backend manages literature retrieval, analysis, gap scoring, and evidence-grounded explanations.

## 🧰 Technology Stack

| Component | Technologies |
|---|---|
| Frontend | Next.js, React, TypeScript |
| Styling | Tailwind CSS |
| Backend | Python, FastAPI |
| API Server | Uvicorn |
| Database | SQLite |
| Scholarly Retrieval | OpenAlex, Semantic Scholar |
| NLP | Text preprocessing, TF-IDF |
| Topic Modeling | Latent Dirichlet Allocation (LDA) |
| Mathematical Analysis | SVD, eigenvalue-based analysis |
| AI / LLM | Retrieval-Augmented Generation (RAG), external LLM API |
| Vector Retrieval | Qdrant, where configured |
| Deployment | Vercel or Render |

*The stack above describes the project's intended and implemented components; individual integrations may depend on the current configuration.*

## 📂 Project Structure

```text
Reasearch_GapX/
│
├── frontend/
│   ├── app/
│   ├── components/
│   ├── package.json
│   └── ...
│
├── backend/
│   ├── main.py
│   ├── app/
│   │   ├── api/
│   │   │   ├── routes.py
│   │   │   └── rag_routes.py
│   │   └── services/
│   │       └── pdf_extraction.py
│   ├── tests/
│   ├── requirements.txt
│   └── ...
│
└── README.md
```

*This is a representative structure. Update it if your actual repository has different folders or files.*

## ⚙️ Installation and Setup

### Prerequisites

Install the following before running the project:

- Python 3.12
- Node.js and npm
- Git
- A supported LLM API key if using external LLM functionality

### 1. Clone the repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd Reasearch_GapX
```

Replace the placeholder with your actual GitHub repository URL.

### 2. Set up the backend

Open a terminal in the project root:

```bash
cd backend
python -m venv venv
```

Activate the virtual environment on Windows:

```bat
venv\Scripts\activate
```

Install the Python dependencies:

```bash
python -m pip install -r requirements.txt
```

Start the FastAPI server:

```bash
python -m uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

If port 8000 is unavailable, try another permitted port, such as 8001.

Open the API documentation:

http://127.0.0.1:8000/docs

### 3. Set up the frontend

Open a second terminal:

```bash
cd frontend
npm install
```

Configure the frontend environment variables according to the variable names used in the application. For example, if the code uses `NEXT_PUBLIC_API_URL`, set it in `frontend/.env.local`:

```env
NEXT_PUBLIC_API_URL=http://127.0.0.1:8000
```

Use the actual variable name expected by your code. Do not expose private API keys through `NEXT_PUBLIC_` variables.

Start the frontend:

```bash
npm run dev
```

Open:

http://localhost:3000

## 🔑 Environment Variables

Configure environment variables according to the services enabled in your installation.

| Variable | Purpose |
|---|---|
| `NEXT_PUBLIC_API_URL` | Backend API base URL, if this is the variable used by the frontend |
| LLM provider API key | Authentication for the configured external LLM provider |
| Scholarly API credentials | Optional credentials if required by the selected provider |
| Database configuration | Database path or connection settings, if configurable |

Create a local environment file for secrets and keep it out of version control. Add required production variables through your hosting provider's environment-variable settings.

**Never commit API keys, passwords, or other secrets to GitHub.**

## 🔄 Research Analysis Workflow

1. **Input:** Provide a research topic, query, or supported research document.
2. **Literature Retrieval:** Retrieve relevant scholarly papers from configured sources.
3. **Corpus Preparation:** Collect and preprocess the available literature.
4. **Topic Discovery:** Apply NLP techniques and LDA to identify research themes.
5. **Topic Relationships:** Analyze topic intersections and shared patterns.
6. **Latent Analysis:** Use SVD and eigenvalue-based techniques to investigate underlying structure.
7. **Temporal Analysis:** Study how topics and relationships evolve across time.
8. **Gap Scoring:** Evaluate candidate gaps using the implemented scoring signals.
9. **Evidence Retrieval:** Retrieve relevant literature passages or supporting records.
10. **AI Explanation:** Generate an evidence-grounded explanation through the configured RAG and LLM pipeline.
11. **Researcher Validation:** Review the evidence and determine whether a candidate gap merits further investigation.

## 🧪 API and Health Checks

When the backend is running, the following endpoints can be useful for initial verification:

| Endpoint | Purpose |
|---|---|
| `/docs` | Interactive API documentation, if enabled |
| `/health` | Health check, if configured |
| `/api/upload` | Upload endpoint, if configured |

OpenAPI documentation and endpoint behavior depend on the active backend configuration. Check `/docs` to inspect the available routes.

## ☁️ Deployment

ResearchGap-X can use separate frontend and backend services.

### Frontend
- Deploy the Next.js application using Render or Vercel.
- Set the frontend root directory to `frontend` if deploying from the repository root.
- Configure the production API base URL.
- Redeploy after changing build-time environment variables.

### Backend
- Deploy the FastAPI application using Render or another compatible Python hosting service.
- Set the root directory to `backend` if required by the repository layout.
- Install dependencies from `requirements.txt`.
- Configure the server start command for the actual FastAPI application entry point.
- Set the required environment variables and allow the production frontend origin through CORS.

### Production considerations

- Verify that both services are live and can communicate.
- Keep private API keys on the backend.
- Configure persistent storage if SQLite data must survive service restarts or redeployments.
- Check hosting limits, timeouts, and logs when processing large documents or long-running AI requests.

## ⚠️ Limitations

- Results depend on the coverage and quality of the retrieved literature.
- Missing papers or metadata may affect topic discovery and gap rankings.
- Topic models and mathematical decompositions are analytical aids, not proof of scientific novelty.
- LLM-generated explanations may contain errors and should be checked against the underlying evidence.
- Large corpora and computationally intensive analyses may require additional memory and processing resources.

## 🔮 Future Enhancements

- Broader scholarly database integrations.
- Improved semantic search and evidence retrieval.
- More comprehensive evaluation of research gap rankings.
- Enhanced visualization of topic evolution and latent relationships.
- Researcher feedback and gap validation workflows.
- Improved scalability and persistent storage for deployed instances.

## 🎓 Project Purpose

ResearchGap-X aims to support researchers and students in navigating large bodies of scientific literature and systematically exploring possible directions for future research.

It combines information retrieval, NLP, mathematical analysis, and generative AI in a single research-support workflow.

## 👨‍💻 Author

**Vedant Kadam**

B.Tech Computer Science and Engineering

Project: ResearchGap-X — AI-Assisted Research Gap Analyzer

---

*Built to make research exploration more systematic, explainable, and evidence-oriented.*

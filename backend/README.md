# Medical EHR ICD-10 Coding Backend

Intelligent Chinese EHR text processing and ICD-10 automatic coding system using multi-agent ranking and knowledge-enhanced retrieval.

## Features

- **Multi-stage NER Pipeline**: Entity extraction using NER-RR, rule-based patterns, and optional HuggingFace models
- **Knowledge Card Generation**: LLM-powered medical knowledge cards for enhanced context
- **Hybrid ICD Retrieval**: CSV-based lexical search + optional FAISS semantic search
- **Multi-Perspective Ranking**: Independent expert, clinician, and outpatient physician rankings
- **Coordinator Synthesis**: LLM-based final code selection from multiple perspectives
- **Real-time Streaming**: Server-Sent Events (SSE) for progressive result delivery
- **Session Management**: SQLite/PostgreSQL-backed conversation history

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                        FastAPI Server                        │
├─────────────────────────────────────────────────────────────┤
│  API Layer (chat, extract, sessions, health)                │
├─────────────────────────────────────────────────────────────┤
│  Agent Pipeline Runner                                       │
│  ├─ NER Step (ner_rr / LLM / rules)                         │
│  ├─ Standardization Step (optional LLM)                     │
│  ├─ Knowledge Card Retrieval (optional PostgreSQL+pgvector) │
│  ├─ ICD Candidate Retrieval (CSV / FAISS / dual)            │
│  ├─ Coarse Ranking (optional LLM grouping)                  │
│  ├─ Fine Ranking (multi-perspective)                        │
│  │   ├─ Expert Coder                                        │
│  │   ├─ Clinical Physician                                  │
│  │   └─ Outpatient Physician                                │
│  └─ Coordinator (LLM synthesis)                             │
├─────────────────────────────────────────────────────────────┤
│  Services Layer                                              │
│  ├─ LLM (OpenAI-compatible API)                             │
│  ├─ NER (ner_rr bridge, rules, HF models)                   │
│  ├─ ICD (catalog search, RAG engine)                        │
│  ├─ Knowledge (PostgreSQL + pgvector + BGE-M3)              │
│  └─ Ranking (fusion strategies)                             │
├─────────────────────────────────────────────────────────────┤
│  Database Layer (SQLAlchemy)                                 │
│  └─ Sessions & Messages (SQLite / PostgreSQL)               │
└─────────────────────────────────────────────────────────────┘
```

## Prerequisites

- Python 3.10+
- pip or uv package manager
- (Optional) PostgreSQL 14+ with pgvector extension
- (Optional) CUDA-capable GPU for local embedding models

## Quick Start

### 1. Clone and Setup

```bash
cd backend
```

### 2. Install Dependencies

```bash
# Using pip
pip install -r requirements.txt

# Or using uv (faster)
uv pip install -r requirements.txt
```

### 3. Configure Environment

```bash
# Copy example configuration
cp .env.example .env

# Edit .env with your settings
# Minimum required: LLM_API_KEY
```

### 4. Run Server

```bash
# Development mode with auto-reload
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

# Production mode
uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 4
```

### 5. Verify Installation

```bash
# Health check
curl http://localhost:8000/api/health

# API documentation
open http://localhost:8000/docs
```

## Configuration

All configuration is done via environment variables. See `.env.example` for comprehensive documentation.

### Essential Configuration

```bash
# LLM Provider (Required)
LLM_BASE_URL=https://api.deepseek.com
LLM_API_KEY=your-api-key-here
LLM_MODEL=deepseek-chat

# Database (Optional, defaults to SQLite)
DATABASE_URL=sqlite:///./icd.db
# Or PostgreSQL:
# DATABASE_URL=postgresql://user:pass@host:5432/dbname

# CORS (Optional, for frontend)
CORS_ORIGINS=http://localhost:5173,http://localhost:8080
```

### Advanced Features

#### Medical Knowledge RAG
Requires PostgreSQL with pgvector extension:

```bash
MEDICAL_KB_PG_URL=postgresql://user:pass@host:5432/medical_kb
MEDICAL_KB_RERANK_MODEL_NAME=/path/to/bge-reranker-v2-m3
BGE_M3_MODEL_NAME=/path/to/bge-m3
```

#### ICD Semantic Search
Requires local embedding models:

```bash
ICD_RAG_ENABLED=true
ICD_RAG_EMBED_MODEL=Alibaba-NLP/gte-multilingual-base
ICD_RAG_INDEX_PATH=/path/to/icd_faiss.index
ICD_RAG_META_PATH=/path/to/icd_faiss_meta.json
```

#### Remote NER Service
Optional external NER-RR service:

```bash
NER_RR_API_URL=http://remote-host:8002/extract
NER_RR_API_TIMEOUT_SEC=120.0
```

## API Endpoints

### Health Check
```bash
GET /api/health
```

### Extract Entities
```bash
POST /api/extract
Content-Type: application/json

{
  "text": "患者男性，65岁，因反复胸痛3天入院..."
}
```

### Session Management
```bash
# List sessions
GET /api/sessions

# Create session
POST /api/sessions
{"title": "Session Name"}

# Get messages
GET /api/sessions/{session_id}/messages

# Update session
PATCH /api/sessions/{session_id}
{"title": "New Name"}

# Delete session
DELETE /api/sessions/{session_id}
```

### ICD Coding Stream
```bash
POST /api/chat/stream
Content-Type: application/json

{
  "session_id": "uuid-here",
  "ehr_text": "患者主诉：胸痛3天..."
}

# Returns SSE stream with events:
# - step: pipeline stage progress
# - entities: extracted medical entities
# - card: knowledge card for entity
# - candidate: ICD candidate code
# - rank: ranking results by perspective
# - token: streaming rationale text
# - final: final ICD codes
# - done: pipeline completion
```

## Project Structure

```
backend/
├── app/
│   ├── agents/          # Pipeline orchestration
│   │   ├── nodes.py     # Individual pipeline steps
│   │   └── runner.py    # Main pipeline runner
│   ├── api/             # FastAPI endpoints
│   │   ├── chat.py      # Streaming ICD coding
│   │   ├── extract.py   # Entity extraction
│   │   ├── health.py    # Health check
│   │   └── sessions.py  # Session management
│   ├── core/            # Core configuration
│   │   ├── config.py    # Pydantic settings
│   │   ├── logger.py    # Logging setup
│   │   └── prompts.py   # LLM prompt templates
│   ├── db/              # Database layer
│   │   ├── crud.py      # CRUD operations
│   │   ├── database.py  # SQLAlchemy setup
│   │   └── models.py    # ORM models
│   ├── schemas/         # Pydantic schemas
│   ├── services/        # Business logic
│   │   ├── llm/         # LLM interactions
│   │   ├── ner/         # Entity extraction
│   │   ├── icd/         # ICD retrieval & ranking
│   │   ├── knowledge/   # Medical knowledge RAG
│   │   ├── embedding/   # Embedding models
│   │   ├── ranking/     # Ranking fusion
│   │   ├── ablation/    # Experiment metrics
│   │   └── utils/       # Utilities
│   ├── data/            # Static data files
│   │   ├── icd10.csv    # ICD-10 code catalog
│   │   └── rag/         # Vector indexes
│   └── main.py          # Application entry point
├── scripts/             # Utility scripts
│   ├── prepare_icd_rag_data.py
│   ├── build_icd_faiss.py
│   └── medical_kb_indexes.sql
├── requirements.txt     # Python dependencies
├── .env.example         # Configuration template
├── .gitignore          # Git ignore patterns
├── README.md           # This file
└── REFACTORING_NOTES.md # Refactoring documentation
```

## Development

### Code Style

- Follow PEP 8 guidelines
- Use type hints throughout
- Add docstrings to all public functions
- Keep functions focused and modular

### Running Tests

```bash
# Install test dependencies
pip install pytest pytest-asyncio pytest-cov

# Run tests
pytest

# With coverage
pytest --cov=app --cov-report=html
```

### Debugging

Enable detailed logging:

```bash
# Set log level in environment or code
export LOG_LEVEL=DEBUG
```

## Deployment

### Docker (Recommended)

```dockerfile
FROM python:3.10-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

### systemd Service

```ini
[Unit]
Description=Medical EHR ICD Coding API
After=network.target

[Service]
Type=simple
User=www-data
WorkingDirectory=/opt/medical_ehr_icd/backend
Environment="PATH=/opt/medical_ehr_icd/venv/bin"
ExecStart=/opt/medical_ehr_icd/venv/bin/uvicorn app.main:app --host 0.0.0.0 --port 8000
Restart=always

[Install]
WantedBy=multi-user.target
```

## Performance Optimization

### Caching
- LLM responses: Consider implementing Redis cache
- ICD catalog: Loaded once at startup
- Embedding models: Singleton pattern with lazy loading

### Concurrency
- Use `asyncio` for I/O-bound operations
- Configure worker count based on CPU cores
- Enable connection pooling for PostgreSQL

### Resource Management
- Set `LLM_HTTP_TIMEOUT_SEC` appropriately
- Configure `SSE_PING_INTERVAL_SEC` for client keep-alive
- Use `FAST_MODE=true` to skip outpatient ranking

## Troubleshooting

### Common Issues

**"No module named 'app'"**
- Ensure you're running from the `backend/` directory
- Check PYTHONPATH includes the backend directory

**"Database locked" (SQLite)**
- Using NullPool for SQLite (already configured)
- Consider PostgreSQL for concurrent access

**"FAISS index not found"**
- Set `ICD_RAG_ENABLED=false` to use CSV-only mode
- Or run `scripts/build_icd_faiss.py` to build index

**"LLM timeout"**
- Increase `LLM_HTTP_TIMEOUT_SEC`
- Check network connectivity to LLM provider
- Verify API key is valid

**High memory usage**
- Disable unused features (HF models, FAISS)
- Reduce `ICD_RECALL_POOL_SIZE`
- Use `FAST_MODE=true`

## Security Considerations

- Never commit `.env` files to version control
- Use environment-specific configurations
- Implement rate limiting for production
- Enable HTTPS in production
- Validate and sanitize all user inputs
- Keep dependencies updated

## License

[Specify your license here]

## Contributing

Contributions welcome! Please:

1. Fork the repository
2. Create a feature branch
3. Make your changes with tests
4. Submit a pull request

## Support

For issues and questions:
- Check the [REFACTORING_NOTES.md](REFACTORING_NOTES.md) for recent changes
- Review API documentation at `/docs`
- Open an issue on the project repository

## Acknowledgments

- Built with FastAPI, SQLAlchemy, and OpenAI-compatible LLMs
- Uses BGE-M3 for medical knowledge retrieval
- ICD-10 catalog based on national clinical version

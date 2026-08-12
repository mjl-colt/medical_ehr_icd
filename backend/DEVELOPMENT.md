# Development Guide

## Development Environment Setup

### Prerequisites

- Python 3.10 or higher
- Git
- Code editor (VS Code recommended)
- Optional: PostgreSQL 14+, Docker

### Initial Setup

```bash
# 1. Clone repository
git clone <repository-url>
cd medical_ehr_icd/backend

# 2. Create virtual environment
python -m venv venv

# Windows
venv\Scripts\activate

# Linux/Mac
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure environment
cp .env.example .env
# Edit .env with your configuration

# 5. Run development server
uvicorn app.main:app --reload
```

### VS Code Configuration

Recommended extensions:
- Python
- Pylance
- Black Formatter
- Ruff

`.vscode/settings.json`:
```json
{
  "python.linting.enabled": true,
  "python.linting.pylintEnabled": false,
  "python.linting.flake8Enabled": true,
  "python.formatting.provider": "black",
  "editor.formatOnSave": true,
  "python.analysis.typeCheckingMode": "basic"
}
```

## Code Organization

### Module Responsibilities

**`app/agents/`** - Pipeline Orchestration
- `runner.py`: Main pipeline execution with SSE streaming
- `nodes.py`: Individual step implementations

**`app/api/`** - HTTP Endpoints
- `chat.py`: Streaming ICD coding endpoint
- `extract.py`: Entity extraction endpoint
- `sessions.py`: Session CRUD operations
- `health.py`: Health check endpoint

**`app/services/`** - Business Logic
- `llm/`: LLM client and prompt management
- `ner/`: Entity extraction services
- `icd/`: ICD retrieval and ranking
- `knowledge/`: Medical knowledge RAG
- `embedding/`: Embedding model management
- `ranking/`: Ranking fusion strategies

**`app/db/`** - Data Persistence
- `models.py`: SQLAlchemy ORM models
- `crud.py`: Database operations
- `database.py`: Database connection setup

**`app/core/`** - Core Infrastructure
- `config.py`: Application settings
- `logger.py`: Logging configuration
- `prompts.py`: LLM prompt templates

## Development Workflow

### Adding a New Feature

1. **Create feature branch**
```bash
git checkout -b feature/your-feature-name
```

2. **Implement changes**
- Write code following project conventions
- Add type hints
- Add docstrings
- Update configuration if needed

3. **Test locally**
```bash
# Run the server
uvicorn app.main:app --reload

# Test endpoints
curl http://localhost:8000/api/health
```

4. **Commit and push**
```bash
git add .
git commit -m "Add: your feature description"
git push origin feature/your-feature-name
```

### Coding Standards

**Function Documentation**
```python
def extract_entities(text: str, *, enable_llm: bool = False) -> List[Dict[str, Any]]:
    """Extract medical entities from EHR text.
    
    Args:
        text: Input EHR text to process
        enable_llm: Whether to use LLM normalization
        
    Returns:
        List of entity dictionaries with keys: raw, type, normalized
        
    Raises:
        ValueError: If text is empty or invalid
    """
```

**Error Handling**
```python
try:
    result = await risky_operation()
except ValueError as exc:
    logger.error(f"Validation error: {exc}")
    raise HTTPException(status_code=400, detail=str(exc))
except Exception as exc:
    logger.exception(f"Unexpected error: {exc}")
    raise HTTPException(status_code=500, detail="Internal server error")
```

**Configuration Access**
```python
from app.core.config import get_settings

settings = get_settings()
if settings.llm_configured:
    # Use LLM
```

**Logging**
```python
from app.core.logger import get_logger

logger = get_logger(__name__)
logger.info("Processing request")
logger.warning("Unusual condition")
logger.error("Error occurred", exc_info=True)
```

## Testing

### Unit Tests

Create tests in `tests/` directory:

```python
# tests/test_ner_service.py
import pytest
from app.services.ner import ner_service

@pytest.mark.asyncio
async def test_extract_entities_basic():
    text = "患者主诉胸痛3天"
    display, pipeline, raw = await ner_service.extract_entities_with_display(text)
    
    assert len(pipeline) > 0
    assert pipeline[0]["type"] in ["disease", "symptom"]
```

### Integration Tests

```python
# tests/test_api_extract.py
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

def test_extract_endpoint():
    response = client.post(
        "/api/extract",
        json={"text": "患者主诉胸痛"}
    )
    assert response.status_code == 200
    assert "entity_display" in response.json()
```

### Running Tests

```bash
# Install test dependencies
pip install pytest pytest-asyncio pytest-cov httpx

# Run all tests
pytest

# Run specific test file
pytest tests/test_ner_service.py

# Run with coverage
pytest --cov=app --cov-report=html

# View coverage report
open htmlcov/index.html
```

## Debugging

### Debug Mode

Set environment variables:
```bash
LOG_LEVEL=DEBUG
FAST_MODE=false
USE_MOCK_SSE=false
```

### Print Debugging

```python
import json
logger.debug(f"State: {json.dumps(state, indent=2, ensure_ascii=False)}")
```

### Interactive Debugging

```python
# Add breakpoint
import pdb; pdb.set_trace()

# Or use built-in breakpoint()
breakpoint()
```

### VS Code Debugging

`.vscode/launch.json`:
```json
{
  "version": "0.2.0",
  "configurations": [
    {
      "name": "FastAPI",
      "type": "python",
      "request": "launch",
      "module": "uvicorn",
      "args": [
        "app.main:app",
        "--reload",
        "--port",
        "8000"
      ],
      "jinja": true,
      "justMyCode": false
    }
  ]
}
```

## Database Management

### Migrations

When changing models:

```bash
# Create migration
alembic revision --autogenerate -m "Add new field"

# Apply migration
alembic upgrade head

# Rollback
alembic downgrade -1
```

### Database Tools

```bash
# SQLite browser
pip install sqlite-web
sqlite_web icd.db

# PostgreSQL client
psql -h localhost -U postgres -d medical_ehr_icd
```

## Performance Profiling

### Timing Analysis

```python
import time

start = time.perf_counter()
result = await expensive_operation()
duration = time.perf_counter() - start
logger.info(f"Operation took {duration:.3f}s")
```

### Memory Profiling

```bash
pip install memory_profiler

# Add decorator
from memory_profiler import profile

@profile
def memory_intensive_function():
    ...

# Run with profiler
python -m memory_profiler app/main.py
```

## Common Development Tasks

### Adding a New Configuration Option

1. Add to `app/core/config.py`:
```python
class Settings(BaseSettings):
    new_feature_enabled: bool = False
    new_feature_timeout: float = 30.0
```

2. Update `.env.example`:
```bash
# New Feature Configuration
NEW_FEATURE_ENABLED=false
NEW_FEATURE_TIMEOUT=30.0
```

3. Document in README.md

### Adding a New API Endpoint

1. Create or update router in `app/api/`:
```python
from fastapi import APIRouter

router = APIRouter(prefix="/new", tags=["new"])

@router.get("/endpoint")
async def new_endpoint():
    return {"status": "ok"}
```

2. Register in `app/main.py`:
```python
from app.api import new_router
app.include_router(new_router.router, prefix="/api")
```

### Adding a New Pipeline Step

1. Add step function in `app/agents/nodes.py`:
```python
async def new_step(state: CodingState) -> Dict[str, Any]:
    """New pipeline step description."""
    result = await process_data(state)
    return {"new_field": result}
```

2. Register in `app/agents/runner.py`:
```python
STEP_SPECS = [
    # ... existing steps
    ("new_step", "new_node", nodes.new_step),
]
```

## Troubleshooting Development Issues

### Import Errors

Ensure you're running from the correct directory:
```bash
cd backend
python -m app.main  # Not recommended
uvicorn app.main:app  # Recommended
```

### Hot Reload Not Working

```bash
# Use --reload flag
uvicorn app.main:app --reload

# Or use watchfiles for better detection
pip install watchfiles
uvicorn app.main:app --reload
```

### Port Already in Use

```bash
# Find process
netstat -ano | findstr :8000  # Windows
lsof -i :8000  # Linux/Mac

# Kill process
taskkill /PID <pid> /F  # Windows
kill -9 <pid>  # Linux/Mac

# Or use different port
uvicorn app.main:app --port 8001
```

### Database Connection Issues

```bash
# Check database file permissions
ls -l icd.db

# Reset database
rm icd.db
# Server will recreate on startup

# For PostgreSQL connection issues
psql -h localhost -U postgres -c "SELECT version();"
```

## Best Practices

1. **Always use type hints**
2. **Write docstrings for public functions**
3. **Handle errors explicitly**
4. **Log important operations**
5. **Use async/await for I/O operations**
6. **Keep functions small and focused**
7. **Test edge cases**
8. **Update documentation when changing APIs**

## Resources

- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [SQLAlchemy Documentation](https://docs.sqlalchemy.org/)
- [Pydantic Documentation](https://docs.pydantic.dev/)
- [Python Type Hints](https://docs.python.org/3/library/typing.html)

## Getting Help

- Check existing documentation
- Search closed issues
- Ask in team chat
- Create detailed issue with reproduction steps

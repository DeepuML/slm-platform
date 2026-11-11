# SLM Platform

Architecture-first starter repository for building, training, evaluating, serving, and monitoring a small language model (SLM).

## Goals

- Reproducible data, tokenizer, training, and evaluation pipelines
- Modular PyTorch model components that can evolve from a baseline Transformer
- FastAPI inference service with health and generation endpoints
- Configuration-driven experiments and container-ready deployment
- Clear separation between research code, production serving, and platform concerns

## Repository layout

```text
.
├── configs/                 # Versioned experiment and runtime configuration
├── data/                    # Local data mount; raw/processed data is not committed
├── docs/                    # Architecture and operational documentation
├── notebooks/               # Exploratory research notebooks
├── scripts/                 # Reproducible operational entry points
├── src/slm_platform/        # Installable application package
│   ├── data/                # Ingestion and dataset preparation
│   ├── evaluation/          # Metrics and benchmark runners
│   ├── models/              # Model and tokenizer implementations
│   ├── serving/             # API and inference adapters
│   └── training/            # Training orchestration and checkpoints
└── tests/                   # Unit and integration tests
```

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
uvicorn slm_platform.serving.app:app --reload
```

The API is available at `http://localhost:8000/docs`.

## Initial API

- `GET /health` - liveness/readiness response
- `POST /v1/generate` - text generation using the configured model adapter

See [docs/architecture.md](docs/architecture.md) for boundaries, data flow, and scaling decisions.

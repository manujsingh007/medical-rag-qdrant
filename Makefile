.PHONY: setup qdrant ingest ingest-small api ui eval test lint up down reset

setup:          ## install dependencies
	uv sync

qdrant:         ## start only Qdrant in Docker (for local development)
	docker run -d --name medrag-qdrant -p 6333:6333 -v medrag-qdrant:/qdrant/storage qdrant/qdrant:latest

ingest:         ## download MedlinePlus and build the index
	uv run medrag-ingest

ingest-small:   ## quick index of 50 topics
	uv run medrag-ingest --limit 50

api:
	uv run uvicorn medrag.api:app --reload --port 8000

ui:
	uv run streamlit run src/medrag/ui.py

eval:           ## retrieval benchmark -> reports/retrieval_eval.md
	uv run medrag-eval

test:
	uv run pytest -q

lint:
	uv run ruff check . && uv run ruff format --check .

up:             ## whole stack in Docker
	docker compose up --build

down:
	docker compose down

reset:          ## delete the index, model cache and downloaded data
	docker compose down -v

.PHONY: install run run-ui run-api test lint docker-build docker-run docker-stop clean help

# ---- default ----
help:
	@echo ""
	@echo "  ⚡ AgentForge — Makefile commands"
	@echo ""
	@echo "  make install       Install all dependencies"
	@echo "  make run           Run full stack (API + UI) locally"
	@echo "  make run-api       Run just the FastAPI backend"
	@echo "  make run-ui        Run just the Streamlit UI"
	@echo "  make test          Run test suite with coverage"
	@echo "  make lint          Lint with ruff"
	@echo "  make docker-build  Build Docker image"
	@echo "  make docker-run    Run full stack via docker-compose"
	@echo "  make docker-stop   Stop docker-compose stack"
	@echo "  make clean         Remove __pycache__, .pyc, temp files"
	@echo ""

# ---- setup ----
install:
	@echo "Installing dependencies..."
	pip install --upgrade pip
	pip install -r requirements.txt
	@echo "Copying .env.example to .env (if .env doesn't exist)..."
	@[ -f .env ] || cp .env.example .env
	@mkdir -p data
	@echo "Done. Edit .env and add your API keys."

# ---- run ----
run:
	@echo "Starting AgentForge (API on :8000, UI on :8501)..."
	@# Run API in background, UI in foreground
	@PYTHONPATH=. uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload &
	@sleep 2
	@PYTHONPATH=. streamlit run ui/app.py --server.port 8501

run-api:
	@echo "Starting FastAPI backend on http://localhost:8000"
	@echo "Docs at http://localhost:8000/docs"
	PYTHONPATH=. uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload

run-ui:
	@echo "Starting Streamlit UI on http://localhost:8501"
	PYTHONPATH=. streamlit run ui/app.py --server.port 8501

# ---- test ----
test:
	@echo "Running tests..."
	PYTHONPATH=. pytest tests/ \
		--cov=. \
		--cov-report=term-missing \
		--cov-omit="tests/*,ui/*" \
		-v \
		--tb=short

test-fast:
	@echo "Running tests (no coverage)..."
	PYTHONPATH=. pytest tests/ -v --tb=short

# ---- lint ----
lint:
	ruff check . --ignore E501
	@echo "Lint passed ✓"

format:
	black .
	ruff check . --fix --ignore E501

# ---- docker ----
docker-build:
	@echo "Building Docker image..."
	docker build -t agentforge:latest .

docker-run:
	@echo "Starting full stack with docker-compose..."
	@[ -f .env ] || (echo "ERROR: .env file not found. Run 'make install' first." && exit 1)
	docker-compose up --build

docker-run-detached:
	docker-compose up --build -d
	@echo "Stack running in background."
	@echo "API:  http://localhost:8000"
	@echo "UI:   http://localhost:8501"
	@echo "Docs: http://localhost:8000/docs"

docker-stop:
	docker-compose down

docker-logs:
	docker-compose logs -f

# ---- clean ----
clean:
	@echo "Cleaning up..."
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete 2>/dev/null || true
	find . -name "*.pyo" -delete 2>/dev/null || true
	find . -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -name ".ruff_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.egg-info" -exec rm -rf {} + 2>/dev/null || true
	find . -name "coverage.xml" -delete 2>/dev/null || true
	find . -name ".coverage" -delete 2>/dev/null || true
	@echo "Clean ✓"

clean-data:
	@echo "WARNING: This will delete your FAISS index!"
	@read -p "Are you sure? [y/N] " confirm && [ "$$confirm" = "y" ] || exit 1
	rm -rf data/
	mkdir -p data
	@echo "Data cleared ✓"

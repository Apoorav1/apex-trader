.PHONY: help install dev-install scaffold db-up db-down db-migrate test test-unit test-integration lint fmt typecheck backtest run clean

PYTHON = python3
PIP = pip3
SRC = src/apex

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*##' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*##"}; {printf "  \033[36m%-20s\033[0m %s\n", $$1, $$2}'

install:  ## Install production dependencies
	$(PIP) install -e .

dev-install:  ## Install dev + production dependencies
	$(PIP) install -e ".[dev]"

db-up:  ## Start PostgreSQL + Redis via docker-compose
	docker-compose up -d postgres redis
	@echo "Waiting for services..."
	@sleep 3

db-down:  ## Stop docker-compose services
	docker-compose down

db-migrate:  ## Run Alembic migrations
	alembic upgrade head

db-seed:  ## Seed universe (S&P 500)
	$(PYTHON) scripts/seed_universe.py

test:  ## Run full test suite with coverage
	pytest tests/ -v --tb=short

test-unit:  ## Run unit tests only
	pytest tests/unit/ -v

test-integration:  ## Run integration tests (requires docker services)
	pytest tests/integration/ -v

test-fast:  ## Run tests without coverage (faster)
	pytest tests/ -v --no-cov --tb=short

lint:  ## Run ruff linter
	ruff check $(SRC) tests/

fmt:  ## Format code with black + isort
	black $(SRC) tests/
	isort $(SRC) tests/

typecheck:  ## Run mypy type checker
	mypy $(SRC)

backtest:  ## Run backtest (1 year, fast smoke test)
	$(PYTHON) scripts/run_backtest.py --start 2023-01-01 --end 2024-01-01 --fast

backtest-full:  ## Run full backtest (2015-2024)
	$(PYTHON) scripts/run_backtest.py --start 2015-01-01 --end 2024-12-31

run:  ## Run APEX daily cycle (paper trading)
	$(PYTHON) scripts/run_apex.py

run-api:  ## Start FastAPI dev server
	uvicorn apex.api.main:app --reload --host 0.0.0.0 --port 8000

run-dashboard:  ## Start React dev server
	cd dashboard && npm run dev

docker-up:  ## Start full stack (API + worker + db)
	docker-compose up -d

docker-logs:  ## Tail docker logs
	docker-compose logs -f apex-api apex-worker

clean:  ## Remove build artifacts and cache
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	rm -rf .cache/apex/features .coverage htmlcov/ dist/ build/

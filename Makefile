.PHONY: help install train api docker test clean

help:
	@echo "Student Dropout Prediction System - Makefile Commands"
	@echo ""
	@echo "  make install      - Install dependencies"
	@echo "  make download     - Download dataset"
	@echo "  make train        - Train the model"
	@echo "  make api          - Start the API server"
	@echo "  make docker       - Build and run Docker containers"
	@echo "  make test         - Run tests"
	@echo "  make mlflow       - Start MLflow UI"
	@echo "  make clean        - Clean generated files"
	@echo ""

install:
	pip install --upgrade pip
	pip install -r requirements.txt

install-dev:
	pip install -r requirements-dev.txt

download:
	python scripts/download_data.py

train:
	python scripts/train_pipeline.py

api:
	python scripts/run_api.py

docker:
	docker-compose up -d

docker-build:
	docker build -t student-dropout-api:latest .

docker-stop:
	docker-compose down

test:
	pytest tests/ -v

test-coverage:
	pytest tests/ --cov=src --cov=api --cov-report=html

mlflow:
	mlflow ui

lint:
	flake8 src/ api/ --max-line-length=120
	black --check src/ api/
	isort --check-only src/ api/

format:
	black src/ api/
	isort src/ api/

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	find . -type f -name "*.pyo" -delete
	find . -type d -name "*.egg-info" -exec rm -rf {} +
	rm -rf .pytest_cache
	rm -rf htmlcov
	rm -rf .coverage

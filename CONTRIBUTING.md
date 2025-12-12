# Contributing to Student Dropout Prediction System

Thank you for your interest in contributing! This document provides guidelines for contributing to the project.

## Getting Started

1. Fork the repository
2. Clone your fork: `git clone <your-fork-url>`
3. Create a virtual environment: `python -m venv venv`
4. Install dependencies: `pip install -r requirements-dev.txt`
5. Create a feature branch: `git checkout -b feature/your-feature-name`

## Development Workflow

### Code Style

We follow PEP 8 style guidelines with some modifications:

- Maximum line length: 120 characters
- Use Black for code formatting
- Use isort for import sorting
- Use flake8 for linting

Format your code before committing:

```bash
make format
```

### Testing

All new features must include tests:

```bash
# Run tests
make test

# Run with coverage
make test-coverage
```

### Commit Messages

Use clear, descriptive commit messages:

```
feat: Add batch prediction endpoint
fix: Resolve memory leak in model loading
docs: Update deployment guide
test: Add integration tests for API
refactor: Simplify feature engineering pipeline
```

### Pull Request Process

1. Update documentation if needed
2. Add tests for new features
3. Ensure all tests pass
4. Update CHANGELOG.md
5. Submit PR with clear description

## Project Structure

```
src/
├── data/           # Data loading and preprocessing
├── features/       # Feature engineering
├── models/         # Model training and evaluation
└── config.py       # Configuration management

api/
├── main.py         # FastAPI application
└── lambda_handler.py  # AWS Lambda handler

tests/
├── test_api.py     # API tests
└── test_models.py  # Model tests
```

## Adding New Features

### New Model

1. Add model class to `src/models/`
2. Update `train.py` to include new model
3. Add tests in `tests/test_models.py`
4. Update configuration in `config/config.yaml`

### New API Endpoint

1. Add endpoint to `api/main.py`
2. Create Pydantic schemas
3. Add tests in `tests/test_api.py`
4. Update API documentation

## Questions?

Open an issue or contact the maintainers.

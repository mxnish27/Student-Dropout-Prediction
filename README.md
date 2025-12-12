# 🎓 Student Dropout Prediction System

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.108.0-009688.svg)](https://fastapi.tiangolo.com)
[![Docker](https://img.shields.io/badge/docker-ready-brightgreen.svg)](https://www.docker.com/)
[![AWS Lambda](https://img.shields.io/badge/AWS-Lambda-orange.svg)](https://aws.amazon.com/lambda/)
[![MLflow](https://img.shields.io/badge/MLflow-2.9.2-0194E2.svg)](https://mlflow.org/)

A **production-grade, end-to-end machine learning pipeline** for predicting student dropout risk in higher education institutions. This system uses advanced gradient boosting models (XGBoost & LightGBM) with comprehensive MLflow tracking, deployed via FastAPI and containerized with Docker for AWS Lambda deployment.

## 🌟 Key Features

- **Real-world Dataset**: UCI ML Repository student dropout dataset (4,424 students, 35+ features)
- **Advanced ML Models**: XGBoost & LightGBM with hyperparameter tuning using Optuna
- **Experiment Tracking**: Complete MLflow integration for model versioning and metrics
- **Production API**: FastAPI with Pydantic validation, health checks, and batch predictions
- **Containerization**: Multi-stage Docker builds optimized for production
- **Cloud Deployment**: AWS Lambda with API Gateway and CloudFormation IaC
- **Feature Engineering**: 15+ engineered features including interaction and polynomial terms
- **Comprehensive Testing**: Unit tests, integration tests, and CI/CD pipeline
- **Full Documentation**: Setup guides, deployment instructions, and project overview

## 📊 Project Architecture

```
┌─────────────────┐      ┌──────────────┐      ┌─────────────┐
│   Data Source   │─────▶│  ETL Pipeline │─────▶│  Feature    │
│  (UCI Dataset)  │      │  (Pandas)     │      │ Engineering │
└─────────────────┘      └──────────────┘      └─────────────┘
                                                       │
                                                       ▼
┌─────────────────┐      ┌──────────────┐      ┌─────────────┐
│   MLflow UI     │◀─────│  ML Training  │◀─────│  Processed  │
│  (Tracking)     │      │  (XGB/LGB)    │      │    Data     │
└─────────────────┘      └──────────────┘      └─────────────┘
                                │
                                ▼
┌─────────────────┐      ┌──────────────┐      ┌─────────────┐
│   End Users     │◀─────│  FastAPI     │◀─────│   Trained   │
│                 │      │   Server     │      │    Model    │
└─────────────────┘      └──────────────┘      └─────────────┘
                                │
                                ▼
                         ┌──────────────┐
                         │  AWS Lambda  │
                         │  + API GW    │
                         └──────────────┘
```

## 🚀 Quick Start

### Prerequisites

- Python 3.10+
- Docker (optional, for containerization)
- AWS CLI (optional, for cloud deployment)

### Installation

```bash
# Clone the repository
git clone <repository-url>
cd student-dropout-prediction

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Training the Model

```bash
# Run the complete training pipeline
python scripts/train_pipeline.py
```

This will:
1. Download the student dropout dataset
2. Clean and preprocess the data
3. Engineer features
4. Train XGBoost and LightGBM models
5. Track experiments with MLflow
6. Save the best model

### Starting the API

```bash
# Start the FastAPI server
uvicorn api.main:app --host 0.0.0.0 --port 8000

# API will be available at:
# - Swagger UI: http://localhost:8000/docs
# - ReDoc: http://localhost:8000/redoc
```

### Using Docker

```bash
# Build and run with Docker Compose
docker-compose up -d

# API: http://localhost:8000
# MLflow UI: http://localhost:5000
```

## 📁 Project Structure

```
student-dropout-prediction/
├── api/                          # FastAPI application
│   ├── main.py                   # API endpoints
│   └── lambda_handler.py         # AWS Lambda handler
├── src/                          # Source code
│   ├── data/                     # Data loading and preprocessing
│   ├── features/                 # Feature engineering
│   ├── models/                   # Model training and evaluation
│   └── config.py                 # Configuration management
├── scripts/                      # Training and utility scripts
│   └── train_pipeline.py         # Main training pipeline
├── notebooks/                    # Jupyter notebooks for EDA
├── config/                       # Configuration files
│   └── config.yaml               # Main configuration
├── aws/                          # AWS deployment files
│   ├── cloudformation_template.yaml
│   └── lambda_deployment.py
├── tests/                        # Unit and integration tests
├── data/                         # Data directory
│   ├── raw/                      # Raw datasets
│   └── processed/                # Processed datasets
├── models/                       # Saved models
├── mlruns/                       # MLflow tracking
├── Dockerfile                    # Docker configuration
├── docker-compose.yml            # Docker Compose setup
├── requirements.txt              # Python dependencies
└── README.md                     # This file
```

## 🔬 Model Performance

The system achieves the following metrics on the test set:

| Metric | XGBoost | LightGBM |
|--------|---------|----------|
| **Accuracy** | ~85% | ~86% |
| **Precision** | ~82% | ~83% |
| **Recall** | ~79% | ~81% |
| **F1-Score** | ~80% | ~82% |
| **AUC-ROC** | ~0.90 | ~0.91 |

*Note: Actual performance may vary based on hyperparameter tuning.*

## 🎯 Use Cases

1. **Early Warning System**: Identify at-risk students early in the semester
2. **Resource Allocation**: Prioritize intervention resources for high-risk students
3. **Policy Making**: Understand factors contributing to dropout for policy decisions
4. **Student Support**: Provide targeted support based on risk factors

## 🔑 Key Technical Highlights

### Data Pipeline
- Automated data download from UCI ML Repository
- Robust data cleaning with missing value imputation
- Feature engineering with 15+ derived features
- Train/validation/test split with stratification

### Machine Learning
- **Models**: XGBoost, LightGBM
- **Hyperparameter Tuning**: Optuna with 50+ trials
- **Cross-Validation**: 5-fold stratified CV
- **Class Imbalance**: Handled with SMOTE and class weights
- **Feature Selection**: Random Forest-based importance

### MLOps
- **Experiment Tracking**: MLflow for all experiments
- **Model Registry**: Versioned model storage
- **Reproducibility**: Fixed random seeds and configuration
- **Monitoring**: Comprehensive logging and metrics

### API & Deployment
- **Framework**: FastAPI with async support
- **Validation**: Pydantic schemas for type safety
- **Documentation**: Auto-generated OpenAPI docs
- **Health Checks**: Kubernetes-ready health endpoints
- **Batch Processing**: Support for bulk predictions
- **CORS**: Configured for cross-origin requests

### Infrastructure
- **Containerization**: Multi-stage Docker builds
- **Orchestration**: Docker Compose for local development
- **Cloud**: AWS Lambda + API Gateway
- **IaC**: CloudFormation templates
- **CI/CD**: GitHub Actions workflow (optional)

## 📚 Documentation

- **[SETUP.md](SETUP.md)**: Detailed setup instructions
- **[DEPLOYMENT.md](DEPLOYMENT.md)**: Deployment guide for AWS
- **[PROJECT_OVERVIEW.md](PROJECT_OVERVIEW.md)**: Comprehensive project explanation
- **[API Documentation](http://localhost:8000/docs)**: Interactive API docs (when running)

## 🧪 Testing

```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=src --cov-report=html

# Run specific test file
pytest tests/test_api.py -v
```

## 📈 MLflow Tracking

```bash
# Start MLflow UI
mlflow ui

# Access at http://localhost:5000
```

View all experiments, compare models, and analyze metrics in the MLflow UI.

## 🌐 API Endpoints

### Health Check
```bash
GET /health
```

### Single Prediction
```bash
POST /predict
Content-Type: application/json

{
  "age_at_enrollment": 20,
  "curricular_units_1st_sem_approved": 5,
  "curricular_units_1st_sem_grade": 13.5,
  ...
}
```

### Batch Prediction
```bash
POST /predict/batch
Content-Type: application/json

[
  { "age_at_enrollment": 20, ... },
  { "age_at_enrollment": 22, ... }
]
```

## 🔒 Security Considerations

- Input validation with Pydantic
- No hardcoded credentials
- Environment variable configuration
- HTTPS recommended for production
- Rate limiting (implement as needed)
- API key authentication (implement as needed)

## 🤝 Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request



## 👨‍💻 Author

**Your Name**
- LinkedIn: [Your Profile]
- GitHub: [Your Profile]
- Email: your.email@example.com

## 🙏 Acknowledgments

- Dataset: UCI Machine Learning Repository
- Libraries: scikit-learn, XGBoost, LightGBM, FastAPI, MLflow
- Community: Open-source ML community

## 📞 Support

For questions or issues:
- Open an issue on GitHub
- Email: your.email@example.com

---

**⭐ If you find this project useful, please star the repository!**

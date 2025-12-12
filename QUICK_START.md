# 🚀 Quick Start Guide

Get the Student Dropout Prediction System running in 5 minutes!

## Prerequisites

- Python 3.10+
- 8GB RAM
- 5GB free disk space

## Installation

```bash
# 1. Clone the repository
git clone <repository-url>
cd student-dropout-prediction

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

## Train the Model

```bash
# Download data and train model (takes 5-10 minutes)
python scripts/train_pipeline.py
```

Expected output:
```
Training XGBoost model...
XGBoost - Val F1: 0.8234, Val AUC: 0.9012

Training LightGBM model...
LightGBM - Val F1: 0.8456, Val AUC: 0.9145

Best Model: lightgbm
Test F1 Score: 0.8227
Test AUC Score: 0.9089
```

## Start the API

```bash
# Start FastAPI server
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

Open your browser:
- **API Docs**: http://localhost:8000/docs
- **Health Check**: http://localhost:8000/health

## Make Your First Prediction

### Using Swagger UI (Easiest)

1. Go to http://localhost:8000/docs
2. Click on `/predict` endpoint
3. Click "Try it out"
4. Use this sample data:

```json
{
  "marital_status": 1,
  "application_mode": 8,
  "course": 33,
  "previous_qualification": 1,
  "nacionality": 1,
  "mothers_qualification": 13,
  "fathers_qualification": 10,
  "mothers_occupation": 6,
  "fathers_occupation": 10,
  "displaced": 1,
  "educational_special_needs": 0,
  "debtor": 0,
  "tuition_fees_up_to_date": 1,
  "gender": 1,
  "scholarship_holder": 0,
  "age_at_enrollment": 20,
  "international": 0,
  "curricular_units_1st_sem_credited": 0,
  "curricular_units_1st_sem_enrolled": 6,
  "curricular_units_1st_sem_evaluations": 6,
  "curricular_units_1st_sem_approved": 5,
  "curricular_units_1st_sem_grade": 13.5,
  "curricular_units_2nd_sem_credited": 0,
  "curricular_units_2nd_sem_enrolled": 6,
  "curricular_units_2nd_sem_evaluations": 6,
  "curricular_units_2nd_sem_approved": 5,
  "curricular_units_2nd_sem_grade": 13.2,
  "unemployment_rate": 10.8,
  "inflation_rate": 1.4,
  "gdp": 1.74
}
```

5. Click "Execute"

Expected response:
```json
{
  "prediction": 0,
  "probability": 0.23,
  "risk_level": "Low",
  "timestamp": "2024-01-15T10:30:00Z"
}
```

### Using curl

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"age_at_enrollment": 20, "curricular_units_1st_sem_approved": 5, ...}'
```

### Using Python

```python
import requests

url = "http://localhost:8000/predict"
data = {
    "age_at_enrollment": 20,
    "curricular_units_1st_sem_approved": 5,
    # ... other fields
}

response = requests.post(url, json=data)
print(response.json())
```

## View Experiments in MLflow

```bash
# Start MLflow UI
mlflow ui

# Open http://localhost:5000
```

## Using Docker (Alternative)

```bash
# Build and run with Docker Compose
docker-compose up -d

# API: http://localhost:8000
# MLflow: http://localhost:5000

# Stop containers
docker-compose down
```

## Next Steps

- Read [SETUP.md](SETUP.md) for detailed setup
- Read [DEPLOYMENT.md](DEPLOYMENT.md) for AWS deployment
- Read [PROJECT_OVERVIEW.md](PROJECT_OVERVIEW.md) for technical details
- Explore notebooks in `notebooks/` directory

## Troubleshooting

### Port Already in Use
```bash
# Use different port
uvicorn api.main:app --port 8001
```

### Module Not Found
```bash
# Add project to PYTHONPATH
export PYTHONPATH="${PYTHONPATH}:$(pwd)"  # Linux/Mac
set PYTHONPATH=%PYTHONPATH%;%CD%  # Windows
```

### Data Download Fails
Download manually from: https://archive.ics.uci.edu/dataset/697/
Save to: `data/raw/student_data.csv`

## Support

- GitHub Issues: [Your Repository]
- Email: your.email@example.com

---

**You're all set! 🎉**

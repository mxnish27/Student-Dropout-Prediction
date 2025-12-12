# 🛠️ Setup Guide - Student Dropout Prediction System

This guide provides detailed instructions for setting up the Student Dropout Prediction System on your local machine.

## Table of Contents

1. [System Requirements](#system-requirements)
2. [Installation Steps](#installation-steps)
3. [Configuration](#configuration)
4. [Data Setup](#data-setup)
5. [Training the Model](#training-the-model)
6. [Running the API](#running-the-api)
7. [Troubleshooting](#troubleshooting)

## System Requirements

### Hardware
- **CPU**: 4+ cores recommended
- **RAM**: 8GB minimum, 16GB recommended
- **Storage**: 5GB free space
- **GPU**: Optional (for faster training)

### Software
- **Operating System**: Windows 10/11, macOS 10.15+, or Linux
- **Python**: 3.10 or higher
- **pip**: Latest version
- **Git**: For cloning the repository
- **Docker**: Optional, for containerization

## Installation Steps

### Step 1: Clone the Repository

```bash
# Clone the repository
git clone <repository-url>
cd student-dropout-prediction
```

### Step 2: Create Virtual Environment

**Windows:**
```powershell
# Create virtual environment
python -m venv venv

# Activate virtual environment
.\venv\Scripts\activate
```

**macOS/Linux:**
```bash
# Create virtual environment
python3 -m venv venv

# Activate virtual environment
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
# Upgrade pip
pip install --upgrade pip

# Install production dependencies
pip install -r requirements.txt

# Install development dependencies (optional)
pip install -r requirements-dev.txt
```

### Step 4: Verify Installation

```bash
# Check Python version
python --version

# Check installed packages
pip list

# Verify key packages
python -c "import pandas, sklearn, xgboost, lightgbm, fastapi, mlflow; print('All packages installed successfully!')"
```

## Configuration

### Step 1: Review Configuration File

Open `config/config.yaml` and review the settings:

```yaml
data:
  test_size: 0.2
  validation_size: 0.1
  random_state: 42

models:
  xgboost:
    n_estimators: 200
    max_depth: 6
    learning_rate: 0.1
  
  lightgbm:
    n_estimators: 200
    max_depth: 6
    learning_rate: 0.1

hyperparameter_tuning:
  enabled: false  # Set to true for hyperparameter tuning
  n_trials: 50
```

### Step 2: Environment Variables (Optional)

Create a `.env` file in the project root:

```bash
# .env
MLFLOW_TRACKING_URI=mlruns
AWS_ACCESS_KEY_ID=your_access_key
AWS_SECRET_ACCESS_KEY=your_secret_key
AWS_DEFAULT_REGION=us-east-1
```

## Data Setup

### Automatic Download (Recommended)

The training pipeline automatically downloads the dataset:

```bash
python scripts/train_pipeline.py
```

The script will:
1. Download data from UCI ML Repository
2. Save to `data/raw/student_data.csv`
3. Proceed with training

### Manual Download (Alternative)

If automatic download fails:

1. Visit: https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success
2. Download the dataset
3. Save as `data/raw/student_data.csv`

### Verify Data

```bash
# Check if data exists
ls data/raw/

# View data info
python -c "import pandas as pd; df = pd.read_csv('data/raw/student_data.csv'); print(df.shape); print(df.head())"
```

## Training the Model

### Step 1: Run Training Pipeline

```bash
# Run complete training pipeline
python scripts/train_pipeline.py
```

**Expected Output:**
```
================================================================================
STUDENT DROPOUT PREDICTION - TRAINING PIPELINE
================================================================================

[STEP 1] Loading data...
Dataset shape: (4424, 37)
Target distribution:
Graduate    2209
Dropout     1421
Enrolled     794

[STEP 2] Cleaning data...
Removed 0 duplicate rows
Data cleaned: (4424, 37)

[STEP 3] Creating features...
Feature engineering completed: (4424, 43)

[STEP 4] Splitting data...
Data split - Train: (3097, 43), Val: (442, 43), Test: (885, 43)

[STEP 5] Preprocessing data...
Training set: (3097, 41)
Validation set: (442, 41)
Test set: (885, 41)

[STEP 6] Advanced feature engineering...
Final feature count: 47

[STEP 7] Using default hyperparameters...

[STEP 8] Training models...
Training XGBoost model...
XGBoost - Val F1: 0.8234, Val AUC: 0.9012

Training LightGBM model...
LightGBM - Val F1: 0.8456, Val AUC: 0.9145

[STEP 9] Evaluating best model on test set...
Test Metrics:
{
  "test_accuracy": 0.8576,
  "test_precision": 0.8312,
  "test_recall": 0.8145,
  "test_f1": 0.8227,
  "test_auc": 0.9089
}

[STEP 10] Saving best model...

================================================================================
TRAINING PIPELINE COMPLETED SUCCESSFULLY!
================================================================================

Best Model: lightgbm
Test F1 Score: 0.8227
Test AUC Score: 0.9089

Model saved to: models/best_model.pkl
Preprocessor saved to: models/preprocessor.pkl

MLflow UI: Run 'mlflow ui' in the project directory
```

### Step 2: View MLflow Experiments

```bash
# Start MLflow UI
mlflow ui

# Open browser to http://localhost:5000
```

In MLflow UI, you can:
- Compare different model runs
- View metrics and parameters
- Download trained models
- Analyze feature importance

### Step 3: Enable Hyperparameter Tuning (Optional)

Edit `config/config.yaml`:

```yaml
hyperparameter_tuning:
  enabled: true
  n_trials: 50
  cv_folds: 5
```

Then run training again:

```bash
python scripts/train_pipeline.py
```

**Note**: Hyperparameter tuning takes significantly longer (30-60 minutes).

## Running the API

### Option 1: Direct Python

```bash
# Start the API server
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload

# API will be available at:
# - Main: http://localhost:8000
# - Docs: http://localhost:8000/docs
# - ReDoc: http://localhost:8000/redoc
```

### Option 2: Docker

```bash
# Build Docker image
docker build -t student-dropout-api .

# Run container
docker run -p 8000:8000 -v $(pwd)/models:/app/models student-dropout-api
```

### Option 3: Docker Compose

```bash
# Start all services (API + MLflow)
docker-compose up -d

# View logs
docker-compose logs -f

# Stop services
docker-compose down
```

### Test the API

**Using curl:**
```bash
# Health check
curl http://localhost:8000/health

# Make prediction
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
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
  }'
```

**Using Python:**
```python
import requests

url = "http://localhost:8000/predict"
data = {
    "marital_status": 1,
    "application_mode": 8,
    "age_at_enrollment": 20,
    # ... other fields
}

response = requests.post(url, json=data)
print(response.json())
```

**Using Swagger UI:**
1. Open http://localhost:8000/docs
2. Click on `/predict` endpoint
3. Click "Try it out"
4. Fill in the request body
5. Click "Execute"

## Troubleshooting

### Issue: Module Not Found

**Error**: `ModuleNotFoundError: No module named 'src'`

**Solution**:
```bash
# Add project root to PYTHONPATH
export PYTHONPATH="${PYTHONPATH}:$(pwd)"  # Linux/Mac
set PYTHONPATH=%PYTHONPATH%;%CD%  # Windows
```

### Issue: Data Download Fails

**Error**: `Error downloading dataset`

**Solution**:
1. Check internet connection
2. Download manually from UCI repository
3. Place in `data/raw/student_data.csv`

### Issue: Out of Memory

**Error**: `MemoryError` during training

**Solution**:
```yaml
# Reduce model complexity in config.yaml
models:
  xgboost:
    n_estimators: 100  # Reduce from 200
    max_depth: 4       # Reduce from 6
```

### Issue: Port Already in Use

**Error**: `Address already in use`

**Solution**:
```bash
# Find process using port 8000
lsof -i :8000  # Mac/Linux
netstat -ano | findstr :8000  # Windows

# Kill the process or use different port
uvicorn api.main:app --port 8001
```

### Issue: Docker Build Fails

**Error**: Docker build errors

**Solution**:
```bash
# Clean Docker cache
docker system prune -a

# Rebuild without cache
docker build --no-cache -t student-dropout-api .
```

### Issue: MLflow UI Not Starting

**Error**: MLflow UI connection refused

**Solution**:
```bash
# Check if port 5000 is available
# Start with different port
mlflow ui --port 5001
```

## Next Steps

After successful setup:

1. **Explore the Data**: Open `notebooks/exploratory_analysis.ipynb`
2. **Experiment**: Try different hyperparameters in `config/config.yaml`
3. **Deploy**: Follow [DEPLOYMENT.md](DEPLOYMENT.md) for AWS deployment
4. **Customize**: Modify the code for your specific use case

## Getting Help

If you encounter issues:

1. Check this troubleshooting section
2. Review logs in `logs/` directory
3. Open an issue on GitHub
4. Contact: your.email@example.com

---

**Congratulations! Your system is now set up and ready to use! 🎉**

import pytest
from fastapi.testclient import TestClient
from api.main import app
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

client = TestClient(app)


def test_root():
    """Test root endpoint"""
    response = client.get("/")
    assert response.status_code == 200
    assert "message" in response.json()
    assert response.json()["message"] == "Student Dropout Prediction API"


def test_health_check():
    """Test health check endpoint"""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert "status" in data
    assert "model_loaded" in data
    assert "preprocessor_loaded" in data
    assert "timestamp" in data


def test_model_info():
    """Test model info endpoint"""
    response = client.get("/model/info")
    assert response.status_code in [200, 503]
    
    if response.status_code == 200:
        data = response.json()
        assert "model_type" in data


def test_predict_endpoint_structure():
    """Test prediction endpoint structure"""
    sample_data = {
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
    
    response = client.post("/predict", json=sample_data)
    assert response.status_code in [200, 503]
    
    if response.status_code == 200:
        data = response.json()
        assert "prediction" in data
        assert "probability" in data
        assert "risk_level" in data
        assert "timestamp" in data
        assert data["prediction"] in [0, 1]
        assert 0 <= data["probability"] <= 1
        assert data["risk_level"] in ["Low", "Medium", "High"]


def test_predict_missing_fields():
    """Test prediction with missing required fields"""
    incomplete_data = {
        "age_at_enrollment": 20,
        "gender": 1
    }
    
    response = client.post("/predict", json=incomplete_data)
    assert response.status_code == 422


def test_predict_invalid_types():
    """Test prediction with invalid data types"""
    invalid_data = {
        "marital_status": "invalid",
        "age_at_enrollment": "twenty"
    }
    
    response = client.post("/predict", json=invalid_data)
    assert response.status_code == 422

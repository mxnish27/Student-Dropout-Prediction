from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from typing import List, Dict, Any
import joblib
import pandas as pd
import numpy as np
from pathlib import Path
import logging
from datetime import datetime

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Student Dropout Prediction API",
    description="Production-grade ML API for predicting student dropout risk using XGBoost/LightGBM",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL_PATH = Path(__file__).parent.parent / "models" / "best_model.pkl"
PREPROCESSOR_PATH = Path(__file__).parent.parent / "models" / "preprocessor.pkl"

model = None
preprocessor = None


class StudentData(BaseModel):
    """Input schema for student data"""
    marital_status: int = Field(..., description="Marital status")
    application_mode: int = Field(..., description="Application mode")
    course: int = Field(..., description="Course ID")
    previous_qualification: int = Field(..., description="Previous qualification")
    nacionality: int = Field(..., description="Nationality")
    mothers_qualification: int = Field(..., description="Mother's qualification")
    fathers_qualification: int = Field(..., description="Father's qualification")
    mothers_occupation: int = Field(..., description="Mother's occupation")
    fathers_occupation: int = Field(..., description="Father's occupation")
    displaced: int = Field(..., description="Displaced (0/1)")
    educational_special_needs: int = Field(..., description="Educational special needs (0/1)")
    debtor: int = Field(..., description="Debtor (0/1)")
    tuition_fees_up_to_date: int = Field(..., description="Tuition fees up to date (0/1)")
    gender: int = Field(..., description="Gender (0/1)")
    scholarship_holder: int = Field(..., description="Scholarship holder (0/1)")
    age_at_enrollment: int = Field(..., description="Age at enrollment")
    international: int = Field(..., description="International student (0/1)")
    curricular_units_1st_sem_credited: int = Field(..., description="1st sem credited units")
    curricular_units_1st_sem_enrolled: int = Field(..., description="1st sem enrolled units")
    curricular_units_1st_sem_evaluations: int = Field(..., description="1st sem evaluations")
    curricular_units_1st_sem_approved: int = Field(..., description="1st sem approved units")
    curricular_units_1st_sem_grade: float = Field(..., description="1st sem grade")
    curricular_units_2nd_sem_credited: int = Field(..., description="2nd sem credited units")
    curricular_units_2nd_sem_enrolled: int = Field(..., description="2nd sem enrolled units")
    curricular_units_2nd_sem_evaluations: int = Field(..., description="2nd sem evaluations")
    curricular_units_2nd_sem_approved: int = Field(..., description="2nd sem approved units")
    curricular_units_2nd_sem_grade: float = Field(..., description="2nd sem grade")
    unemployment_rate: float = Field(..., description="Unemployment rate")
    inflation_rate: float = Field(..., description="Inflation rate")
    gdp: float = Field(..., description="GDP")


class PredictionResponse(BaseModel):
    """Response schema for predictions"""
    prediction: int = Field(..., description="Prediction: 0 (Not Dropout), 1 (Dropout)")
    probability: float = Field(..., description="Dropout probability")
    risk_level: str = Field(..., description="Risk level: Low, Medium, High")
    timestamp: str = Field(..., description="Prediction timestamp")


class HealthResponse(BaseModel):
    """Health check response"""
    status: str
    model_loaded: bool
    preprocessor_loaded: bool
    timestamp: str


@app.on_event("startup")
async def load_models():
    """Load models on startup"""
    global model, preprocessor
    
    try:
        if MODEL_PATH.exists():
            model = joblib.load(MODEL_PATH)
            logger.info(f"Model loaded from {MODEL_PATH}")
        else:
            logger.warning(f"Model not found at {MODEL_PATH}")
        
        if PREPROCESSOR_PATH.exists():
            preprocessor = joblib.load(PREPROCESSOR_PATH)
            logger.info(f"Preprocessor loaded from {PREPROCESSOR_PATH}")
        else:
            logger.warning(f"Preprocessor not found at {PREPROCESSOR_PATH}")
            
    except Exception as e:
        logger.error(f"Error loading models: {e}")


@app.get("/", response_model=Dict[str, str])
async def root():
    """Root endpoint"""
    return {
        "message": "Student Dropout Prediction API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health"
    }


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    return HealthResponse(
        status="healthy" if (model is not None and preprocessor is not None) else "unhealthy",
        model_loaded=model is not None,
        preprocessor_loaded=preprocessor is not None,
        timestamp=datetime.utcnow().isoformat()
    )


@app.post("/predict", response_model=PredictionResponse)
async def predict(student: StudentData):
    """Predict student dropout risk"""
    
    if model is None or preprocessor is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model or preprocessor not loaded"
        )
    
    try:
        input_data = pd.DataFrame([student.dict()])
        
        column_mapping = {
            'marital_status': 'Marital status',
            'application_mode': 'Application mode',
            'course': 'Course',
            'previous_qualification': 'Previous qualification',
            'nacionality': 'Nacionality',
            'mothers_qualification': "Mother's qualification",
            'fathers_qualification': "Father's qualification",
            'mothers_occupation': "Mother's occupation",
            'fathers_occupation': "Father's occupation",
            'displaced': 'Displaced',
            'educational_special_needs': 'Educational special needs',
            'debtor': 'Debtor',
            'tuition_fees_up_to_date': 'Tuition fees up to date',
            'gender': 'Gender',
            'scholarship_holder': 'Scholarship holder',
            'age_at_enrollment': 'Age at enrollment',
            'international': 'International',
            'curricular_units_1st_sem_credited': 'Curricular units 1st sem (credited)',
            'curricular_units_1st_sem_enrolled': 'Curricular units 1st sem (enrolled)',
            'curricular_units_1st_sem_evaluations': 'Curricular units 1st sem (evaluations)',
            'curricular_units_1st_sem_approved': 'Curricular units 1st sem (approved)',
            'curricular_units_1st_sem_grade': 'Curricular units 1st sem (grade)',
            'curricular_units_2nd_sem_credited': 'Curricular units 2nd sem (credited)',
            'curricular_units_2nd_sem_enrolled': 'Curricular units 2nd sem (enrolled)',
            'curricular_units_2nd_sem_evaluations': 'Curricular units 2nd sem (evaluations)',
            'curricular_units_2nd_sem_approved': 'Curricular units 2nd sem (approved)',
            'curricular_units_2nd_sem_grade': 'Curricular units 2nd sem (grade)',
            'unemployment_rate': 'Unemployment rate',
            'inflation_rate': 'Inflation rate',
            'gdp': 'GDP'
        }
        
        input_data.rename(columns=column_mapping, inplace=True)
        
        prediction = model.predict(input_data)[0]
        probability = model.predict_proba(input_data)[0][1]
        
        if probability < 0.3:
            risk_level = "Low"
        elif probability < 0.7:
            risk_level = "Medium"
        else:
            risk_level = "High"
        
        return PredictionResponse(
            prediction=int(prediction),
            probability=float(probability),
            risk_level=risk_level,
            timestamp=datetime.utcnow().isoformat()
        )
        
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction failed: {str(e)}"
        )


@app.post("/predict/batch", response_model=List[PredictionResponse])
async def predict_batch(students: List[StudentData]):
    """Batch prediction endpoint"""
    
    if model is None or preprocessor is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model or preprocessor not loaded"
        )
    
    try:
        results = []
        for student in students:
            result = await predict(student)
            results.append(result)
        
        return results
        
    except Exception as e:
        logger.error(f"Batch prediction error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Batch prediction failed: {str(e)}"
        )


@app.get("/model/info")
async def model_info():
    """Get model information"""
    
    if model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not loaded"
        )
    
    return {
        "model_type": type(model).__name__,
        "model_path": str(MODEL_PATH),
        "preprocessor_path": str(PREPROCESSOR_PATH)
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

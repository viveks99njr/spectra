from fastapi import FastAPI, HTTPException, Depends, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
import os

import backend.database as database
import backend.model_service as model_service

app = FastAPI(title="ASD Screening System API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize DB on startup
@app.on_event("startup")
def startup_event():
    database.init_db()

# --- Pydantic Models --- #

class UserLogin(BaseModel):
    username: str
    password: str

class StudentCreate(BaseModel):
    first_name: str
    last_name: str
    age: int
    sex: int
    jaundice: int
    family_history: int
    user_id: int # In a real app, this comes from an auth token

class ScreeningCreate(BaseModel):
    student_id: int
    observer: str
    answers: List[int] # A1 to A10
    adaptive_responses: Dict[str, List[int]]
    followup: Dict[str, int]

class PredictRequest(BaseModel):
    student_id: int
    answers: List[int]

# --- API Routes --- #

@app.post("/api/register")
def register(user: UserLogin):
    user_id = database.create_user(user.username, user.password)
    if not user_id:
        raise HTTPException(status_code=400, detail="Username already exists")
    return {"id": user_id, "username": user.username}

@app.post("/api/login")
def login(user: UserLogin):
    db_user = database.get_user(user.username, user.password)
    if not db_user:
        raise HTTPException(status_code=401, detail="Invalid username or password")
    return {"id": db_user["id"], "username": db_user["username"]}

@app.post("/api/students")
def create_student(student: StudentCreate):
    student_id = database.create_student(
        student.user_id, student.first_name, student.last_name, 
        student.age, student.sex, student.jaundice, student.family_history
    )
    return {"id": student_id}

@app.get("/api/users/{user_id}/students")
def get_students(user_id: int):
    return database.get_students(user_id)

@app.get("/api/students/{student_id}")
def get_student(student_id: int):
    student = database.get_student(student_id)
    if not student:
        raise HTTPException(status_code=404, detail="Student not found")
    return student

@app.post("/api/screenings/predict")
def predict_screening(req: PredictRequest):
    student = database.get_student(req.student_id)
    if not student:
        raise HTTPException(status_code=404, detail="Student not found")
        
    try:
        result = model_service.predict_risk(
            answers=req.answers, 
            age=student["age"], 
            sex=student["sex"], 
            jaundice=student["jaundice"], 
            family_history=student["family_history"]
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/screenings")
def save_screening(screening: ScreeningCreate):
    student = database.get_student(screening.student_id)
    if not student:
        raise HTTPException(status_code=404, detail="Student not found")
        
    try:
        # Re-run prediction to get exact risk and shap given answers
        pred = model_service.predict_risk(
            answers=screening.answers, 
            age=student["age"], 
            sex=student["sex"], 
            jaundice=student["jaundice"], 
            family_history=student["family_history"]
        )
        
        screening_id = database.create_screening(
            student_id=screening.student_id,
            observer=screening.observer,
            risk_percent=pred["risk_percent"],
            risk_level=pred["risk_level"],
            confidence=pred["confidence"],
            next_date=pred["next_screening_date"],
            answers=screening.answers,
            shap_features=pred["shap_top_features"],
            adaptive_responses=screening.adaptive_responses,
            followup=screening.followup
        )
        return {"id": screening_id, "prediction": pred}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/students/{student_id}/screenings")
def get_student_screenings(student_id: int):
    return database.get_screenings_for_student(student_id)

@app.get("/api/users/{user_id}/dashboard")
def get_dashboard_stats(user_id: int):
    screenings = database.get_all_screenings(user_id)
    total_screenings = len(screenings)
    high_risk = sum(1 for s in screenings if s['risk_level'] == 'HIGH')
    moderate_risk = sum(1 for s in screenings if s['risk_level'] == 'MODERATE')
    low_risk = sum(1 for s in screenings if s['risk_level'] == 'LOW')
    
    # recent screenings
    recent = screenings[:5] if total_screenings > 0 else []
    
    return {
        "stats": {
            "total": total_screenings,
            "high": high_risk,
            "moderate": moderate_risk,
            "low": low_risk
        },
        "recent_screenings": recent
    }

# Mount static files at the root
frontend_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "frontend")
if os.path.exists(frontend_path):
    app.mount("/", StaticFiles(directory=frontend_path, html=True), name="frontend")
else:
    @app.get("/")
    def root():
        return {"message": "Frontend not found! Make sure 'frontend' directory exists."}

if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run(app, host="0.0.0.0", port=port)

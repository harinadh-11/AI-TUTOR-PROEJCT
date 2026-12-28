                                              

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from routers.lesson import router as lesson_router
from routers import Image
from routers import viva
from routers import video_quiz
from routers import gpt_router
from routers.dsa import router as dsa_router
    

# Create FastAPI application
app = FastAPI(
    title="AI Tutor - Unified Learning Platform",
    description="AI-powered learning platform for university students",
    version="1.0.0"

)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)





# Register lesson generator router
app.include_router(lesson_router)

# Register image explanation router
app.include_router(Image.router)

# Register viva evaluation router
app.include_router(viva.router)

# Register video quiz router
app.include_router(video_quiz.router)

# Register GPT router
app.include_router(gpt_router.router)

# Register DSA router
app.include_router(dsa_router)

# Root endpoint
@app.get("/")
def home():
    return {
        "message": "Welcome to AI Tutor Platform",
        "status": "Running"
    }


# Health check endpoint
@app.get("/health")
def health_check():
    return {
        "status": "Healthy",
        "service": "AI Tutor Backend"
    }


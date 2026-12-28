from pydantic import BaseModel, Field
from typing import List

class LessonOutput(BaseModel):
    topic: str
    explanation: str
    key_points: List[str]
    examples: List[str]
    summary: str

class ImageExplanationOutput(BaseModel):
    """
    Defines the structured response generated
    by the Image Explanation feature.
    """
    topic: str
    image_overview: str
    component_identification: List[str]
    step_by_step_explanation: List[str]
    practical_example: str
    key_learning_points: list[str]
    summary: str

class VivaEvaluationOutput(BaseModel):
    # The original viva question
    question: str
    # What the student spoke (converted into text)
    transcript: str
    # Overall score out of 10
    score: float = Field(ge=0, le=10)
    # Overall evaluation
    assessment: str
    # Concepts explained correctly
    strengths: list[str]
    # Important points missed by the student
    missing_points: list[str]
    # Suggestions for improvement
    improvement_suggestions: list[str]
    # A sample ideal answer
    ideal_answer: str
    # Final feedback for the student
    feedback: str



class VivaQuestionOutput(BaseModel):

    # Subject selected by the student
    subject: str
    # Topic selected by the student
    topic: str
    # Difficulty level
    student_level: str
    # AI-generated viva question
    question: str
    # What the student should focus on
    expected_learning_points: list[str]

class VideoQuizQuestion(BaseModel):
    question: str
    options: List[str]
    correct_answer: str 
    explanation: str
    difficulty: str
class VideoQuizOutput(BaseModel):
    topic: str
    video_summary: str
    questions: List[VideoQuizQuestion]
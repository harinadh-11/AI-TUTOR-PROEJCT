
from pathlib import Path
from google import genai
from google.genai import types
from config import settings
from schemas import LessonOutput

# Create Gemini API client
client = genai.Client(api_key=settings.GEMINI_API_KEY)

# Locate the lesson prompt file
PROMPT_FILE = (
    Path(__file__).resolve().parent.parent
    / "prompts"
    / "lesson_prompt.txt"
)


# Read the prompt
def load_lesson_prompt():
    with open(PROMPT_FILE, "r", encoding="utf-8") as file:
        return file.read()


# Generate a lesson using Gemini
def generate_lesson(topic: str, student_level: str):

    # Load prompt
    prompt = load_lesson_prompt()

    # Replace placeholders
    final_prompt = prompt.format(
        topic=topic,
        student_level=student_level
    )

    # Call Gemini API
    response = client.models.generate_content(
        model=settings.GEMINI_MODEL,
        contents=final_prompt,
        config=types.GenerateContentConfig(
            temperature=0.3,
            response_mime_type="application/json",
            response_schema=LessonOutput
        )
    )

    # Validate and return the structured response
    if response.parsed is not None:
        return response.parsed

    return LessonOutput.model_validate_json(response.text)


def generate_text_response(prompt: str) -> str:
    response = client.models.generate_content(
        model=settings.GEMINI_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.3
        )
    )

    if response.text:
        return response.text.strip()

    return "Sorry, I could not generate a response. Please try again."


# Locate the DSA RAG prompt file
DSA_RAG_PROMPT_FILE = (
    Path(__file__).resolve().parent.parent
    / "prompts"
    / "dsa_rag_prompt.txt"
)


# Load the DSA RAG prompt
def load_dsa_rag_prompt():
    with open(DSA_RAG_PROMPT_FILE, "r", encoding="utf-8") as file:
        return file.read()


# Generate an answer using retrieved DSA knowledge
def generate_dsa_answer(question: str, retrieved_context: str):

    # Load the DSA RAG prompt
    prompt = load_dsa_rag_prompt()

    # Insert student question and retrieved knowledge
    final_prompt = prompt.format(
        question=question,
        context=retrieved_context
    )

    # Call Gemini API
    response = client.models.generate_content(
        model=settings.GEMINI_MODEL,
        contents=final_prompt,
        config=types.GenerateContentConfig(
            temperature=0.3
        )
    )

    # Return generated answer
    if response.text:
        return response.text.strip()

    return "Sorry, I could not generate an answer. Please try again."

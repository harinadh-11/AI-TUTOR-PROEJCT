
from fastapi import (
    APIRouter,
    UploadFile,
    File,
    Form,
    HTTPException
)
from starlette.concurrency import run_in_threadpool
from services.video_quiz_service import generate_video_quiz
from schemas import VideoQuizOutput

# -------------------------------------------------
# CREATE ROUTER
# -------------------------------------------------

router = APIRouter(
    prefix="/api/video-quiz",
    tags=["Video Quiz Generation"]
)


# -------------------------------------------------
# VIDEO VALIDATION SETTINGS
# -------------------------------------------------

MAX_VIDEO_SIZE = 100 * 1024 * 1024  # 100 MB

ALLOWED_VIDEO_TYPES = [
    "video/mp4",
    "video/quicktime",
    "video/webm"
]


# -------------------------------------------------
# GENERATE QUIZ FROM VIDEO
# -------------------------------------------------

@router.post(
    "/generate",
    response_model=VideoQuizOutput
)
async def create_video_quiz(
    video: UploadFile = File(...),
    subject: str = Form(...),
    topic: str = Form(...),
    student_level: str = Form(...)
):
    try:
        # Step 1: Validate video format
        if video.content_type not in ALLOWED_VIDEO_TYPES:
            raise HTTPException(
                status_code=415,
                detail="Unsupported video format. Upload MP4, MOV or WEBM."
            )
        # Step 2: Read video content
        video_bytes = await video.read(
            MAX_VIDEO_SIZE + 1
        )
        # Step 3: Check empty video
        if not video_bytes:
            raise HTTPException(
                status_code=400,
                detail="Uploaded video is empty."
            )
        # Step 4: Check video size
        if len(video_bytes) > MAX_VIDEO_SIZE:
            raise HTTPException(
                status_code=413,
                detail="Video size must not exceed 100 MB."
            )
        # Step 5: Generate quiz using Gemini
        result = await run_in_threadpool(
            generate_video_quiz,
            video_bytes,
            video.content_type,
            subject,
            topic,
            student_level
        )
        # Step 6: Return generated quiz
        return result
    except HTTPException:
        raise
    except Exception as e:
        print("Video Quiz Generation Error:", str(e))
        raise HTTPException(
            status_code=500,
            detail="Unable to generate quiz from the uploaded video."
        )
    finally:
        await video.close()
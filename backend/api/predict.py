
from pathlib import Path

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from backend.models.clip_model import predict_image

router = APIRouter()

UPLOAD_DIR = Path("data/uploads")


class PredictionRequest(BaseModel):
    labels: list[str]


@router.post("/predict/{filename}")
def predict(filename: str, request: PredictionRequest):

    # Find uploaded image
    image_path = UPLOAD_DIR / filename

    if not image_path.is_file():
        raise HTTPException(status_code=404, detail="File not found")

    # Only process images with CLIP
    if image_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
        raise HTTPException(
            status_code=415,
            detail="CLIP image prediction supports JPG and PNG only"
        )

    if not request.labels:
        raise HTTPException(status_code=400, detail="Labels are required")

    try:
        results = predict_image(str(image_path), request.labels)

        return {
            "filename": filename,
            "predictions": results
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

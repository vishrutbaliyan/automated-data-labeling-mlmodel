from typing import Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from backend.active_learning.pipeline import evaluate_and_route
from backend.active_learning.scoring import score_clip_prediction
from backend.active_learning.store import get_threshold
from backend.models.clip_model import predict_image
from backend.storage.s3_service import ensure_local_file

router = APIRouter()

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


class PredictionRequest(BaseModel):
    labels: list[str]
    confidence_threshold: Optional[float] = None


@router.post("/predict/{filename}")
def predict(filename: str, request: PredictionRequest):
    image_path = ensure_local_file(
        filename=filename,
        allowed_extensions=IMAGE_EXTENSIONS,
        unsupported_detail="CLIP image prediction supports JPG and PNG only",
    )

    if not request.labels:
        raise HTTPException(status_code=400, detail="Labels are required")

    threshold = (
        request.confidence_threshold
        if request.confidence_threshold is not None
        else get_threshold()
    )

    try:
        results = predict_image(str(image_path), request.labels)
        top_label = results[0]["label"] if results else None
        scoring = score_clip_prediction(results, threshold=threshold)
        al_summary, labeled_storage = evaluate_and_route(
            filename=filename,
            local_path=image_path,
            model_type="clip",
            scoring=scoring,
            prediction_payload={"predictions": results},
            predicted_label=top_label,
            candidate_labels=request.labels,
            primary_label_for_s3=top_label,
        )

        return {
            "filename": filename,
            "top_label": top_label,
            "predictions": results,
            "active_learning": al_summary,
            "labeled_storage": labeled_storage,
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))

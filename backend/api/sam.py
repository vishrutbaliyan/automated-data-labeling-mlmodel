import traceback
from typing import Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field, field_validator

from backend.active_learning.pipeline import evaluate_and_route
from backend.active_learning.scoring import score_sam_prediction
from backend.active_learning.store import get_threshold
from backend.models.sam_model import (
    segment_and_label,
    segment_auto,
    segment_with_prompts,
)
from backend.storage import ensure_local_file

router = APIRouter(prefix="/sam", tags=["SAM"])

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


class SamSegmentRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "pred_iou_thresh": 0.85,
                "stability_score_thresh": 0.9,
                "points_per_crop": 16,
                "max_regions": 25,
            }
        }
    )

    points: Optional[list[list[float]]] = Field(
        default=None, description="Optional point prompts [[x, y], ...]"
    )
    point_labels: Optional[list[int]] = Field(
        default=None, description="1 for foreground, 0 for background"
    )
    boxes: Optional[list[list[float]]] = Field(
        default=None, description="Optional bounding boxes [[x1, y1, x2, y2], ...]"
    )
    pred_iou_thresh: float = 0.85
    stability_score_thresh: float = 0.90
    points_per_crop: int = 16
    max_regions: int = 25
    confidence_threshold: Optional[float] = None

    @field_validator("points")
    @classmethod
    def validate_points(cls, value: Optional[list[list[float]]]):
        if value is not None:
            for pt in value:
                if len(pt) != 2:
                    raise ValueError("Each point must be [x, y]")
        return value

    @field_validator("boxes")
    @classmethod
    def validate_boxes(cls, value: Optional[list[list[float]]]):
        if value is not None:
            for box in value:
                if len(box) != 4:
                    raise ValueError("Each box must be [x1, y1, x2, y2]")
        return value


class SamLabelRequest(SamSegmentRequest):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "labels": ["person", "car", "dog", "cat", "building", "object"],
                "pred_iou_thresh": 0.85,
                "stability_score_thresh": 0.9,
                "points_per_crop": 16,
                "max_regions": 20,
                "top_k_labels": 3,
            }
        }
    )

    labels: list[str]
    top_k_labels: int = 3


def _resolve_uploaded_image(filename: str):
    return ensure_local_file(
        filename=filename,
        allowed_extensions=IMAGE_EXTENSIONS,
        unsupported_detail="SAM supports JPG and PNG images only",
    )


@router.post("/segment/{filename}")
def sam_segment(filename: str, request: Optional[SamSegmentRequest] = None):
    image_path = _resolve_uploaded_image(filename)
    req = request or SamSegmentRequest()
    threshold = (
        req.confidence_threshold
        if req.confidence_threshold is not None
        else get_threshold()
    )

    try:
        if req.points or req.boxes:
            result = segment_with_prompts(
                image_path=str(image_path),
                points=req.points,
                point_labels=req.point_labels,
                boxes=req.boxes,
            )
        else:
            result = segment_auto(
                image_path=str(image_path),
                pred_iou_thresh=req.pred_iou_thresh,
                stability_score_thresh=req.stability_score_thresh,
                points_per_crop=req.points_per_crop,
                max_regions=req.max_regions,
            )

        scoring = score_sam_prediction(result, threshold=threshold, labeled=False)
        al_summary, labeled_storage = evaluate_and_route(
            filename=filename,
            local_path=image_path,
            model_type="sam",
            scoring=scoring,
            prediction_payload=result,
        )
        return {
            "filename": filename,
            **result,
            "active_learning": al_summary,
            "labeled_storage": labeled_storage,
        }
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(exc))


@router.post("/label/{filename}")
def sam_label_regions(filename: str, request: SamLabelRequest):
    image_path = _resolve_uploaded_image(filename)
    if not request.labels:
        raise HTTPException(status_code=400, detail="Labels are required")

    threshold = (
        request.confidence_threshold
        if request.confidence_threshold is not None
        else get_threshold()
    )

    try:
        result = segment_and_label(
            image_path=str(image_path),
            labels=request.labels,
            points=request.points,
            point_labels=request.point_labels,
            boxes=request.boxes,
            pred_iou_thresh=request.pred_iou_thresh,
            stability_score_thresh=request.stability_score_thresh,
            points_per_crop=request.points_per_crop,
            max_regions=request.max_regions,
            top_k_labels=request.top_k_labels,
        )
        regions = result.get("regions", [])
        dominant_label = None
        if regions:
            best_region = max(regions, key=lambda r: r.get("top_score", 0.0))
            dominant_label = best_region.get("top_label")

        scoring = score_sam_prediction(result, threshold=threshold, labeled=True)
        al_summary, labeled_storage = evaluate_and_route(
            filename=filename,
            local_path=image_path,
            model_type="sam_clip",
            scoring=scoring,
            prediction_payload=result,
            predicted_label=dominant_label,
            candidate_labels=request.labels,
            primary_label_for_s3=dominant_label,
        )
        return {
            "filename": filename,
            "dominant_label": dominant_label,
            **result,
            "active_learning": al_summary,
            "labeled_storage": labeled_storage,
        }
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(exc))

import traceback
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field, field_validator

from backend.models.sam_model import (
    segment_and_label,
    segment_auto,
    segment_with_prompts,
)

router = APIRouter(prefix="/sam", tags=["SAM"])

UPLOAD_DIR = Path("data/uploads")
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


def _resolve_uploaded_image(filename: str) -> Path:
    image_path = UPLOAD_DIR / filename
    if not image_path.is_file():
        raise HTTPException(status_code=404, detail="File not found")
    if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
        raise HTTPException(
            status_code=415,
            detail="SAM supports JPG and PNG images only",
        )
    return image_path


@router.post("/segment/{filename}")
def sam_segment(filename: str, request: Optional[SamSegmentRequest] = None):
    image_path = _resolve_uploaded_image(filename)
    req = request or SamSegmentRequest()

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
        return {"filename": filename, **result}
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
        return {"filename": filename, **result}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(exc))

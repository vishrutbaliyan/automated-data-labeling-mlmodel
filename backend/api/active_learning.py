import traceback
from typing import Literal, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from backend.active_learning.pipeline import rescore_pending_items, review_and_learn
from backend.active_learning.store import get_item, get_queue, get_stats, set_threshold

router = APIRouter(prefix="/active-learning", tags=["Active Learning"])


class ThresholdConfigRequest(BaseModel):
    model_config = ConfigDict(json_schema_extra={"example": {"confidence_threshold": 0.8}})

    confidence_threshold: float = Field(
        ...,
        gt=0.0,
        le=1.0,
        description="Predictions below this score (e.g. 0.80 = 80%) are flagged for review",
    )


class ReviewSubmissionRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "action": "correct",
                "corrected_label": "cat",
                "auto_retrain": True,
                "notes": "Verified by human annotator",
            }
        }
    )

    action: Literal["correct", "approve", "reject"] = "correct"
    corrected_label: Optional[str] = Field(
        default=None,
        description="Corrected label for CLIP / SAM+CLIP / document classification",
    )
    corrected_regions: Optional[list[dict]] = Field(
        default=None,
        description="Optional per-region corrections [{region_id, corrected_label, valid}]",
    )
    rejected_region_ids: Optional[list[int]] = None
    corrected_entities: Optional[list[dict]] = Field(
        default=None,
        description="Optional LayoutLM entity corrections [{text, label}]",
    )
    corrected_qa: Optional[list[dict]] = Field(
        default=None,
        description="Optional LayoutLM QA corrections [{question, answer}]",
    )
    points: Optional[list[list[float]]] = None
    point_labels: Optional[list[int]] = None
    boxes: Optional[list[list[float]]] = None
    notes: Optional[str] = None
    auto_retrain: bool = True


class RetrainRequest(BaseModel):
    model_type: Literal["all", "clip", "sam", "layoutlm"] = "all"


class RescoreRequest(BaseModel):
    model_type: Optional[str] = None
    confidence_threshold: Optional[float] = None
    limit: int = 50


@router.get("/queue")
def list_review_queue(
    status: Literal[
        "pending_review", "corrected", "approved", "auto_approved", "all"
    ] = "pending_review",
    model_type: Optional[str] = None,
    limit: int = 50,
):
    items = get_queue(status=status, model_type=model_type, limit=limit)
    return {
        "status_filter": status,
        "count": len(items),
        "items": items,
    }


@router.get("/items/{item_id}")
def get_review_item(item_id: str):
    item = get_item(item_id)
    if item is None:
        raise HTTPException(status_code=404, detail="Review item not found")
    return item


@router.get("/stats")
def active_learning_stats():
    return get_stats()


@router.post("/config")
def update_threshold(request: ThresholdConfigRequest):
    updated = set_threshold(request.confidence_threshold)
    return {"confidence_threshold": updated}


@router.post("/review/{item_id}")
def submit_review(item_id: str, request: ReviewSubmissionRequest):
    try:
        return review_and_learn(
            item_id=item_id,
            action=request.action,
            corrected_label=request.corrected_label,
            corrected_regions=request.corrected_regions,
            rejected_region_ids=request.rejected_region_ids,
            corrected_entities=request.corrected_entities,
            corrected_qa=request.corrected_qa,
            points=request.points,
            point_labels=request.point_labels,
            boxes=request.boxes,
            notes=request.notes,
            auto_retrain=request.auto_retrain,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except HTTPException:
        raise
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(exc))


@router.post("/retrain")
def retrain_models(request: Optional[RetrainRequest] = None):
    req = request or RetrainRequest()
    try:
        from backend.active_learning.learner import train_model

        return {"results": train_model(req.model_type)}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(exc))


@router.post("/rescore")
def rescore_queue(request: Optional[RescoreRequest] = None):
    req = request or RescoreRequest()
    try:
        return rescore_pending_items(
            model_type=req.model_type,
            confidence_threshold=req.confidence_threshold,
            limit=req.limit,
        )
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(exc))

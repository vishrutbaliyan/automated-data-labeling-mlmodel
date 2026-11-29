import traceback
from typing import Literal, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from backend.active_learning.pipeline import evaluate_and_route
from backend.active_learning.scoring import score_layoutlm_prediction
from backend.active_learning.store import get_threshold
from backend.models.layoutlm_model import (
    analyze_document,
    answer_questions,
    extract_embeddings,
    predict_entities,
)
from backend.storage import ensure_local_file

router = APIRouter(prefix="/layoutlm", tags=["LayoutLM"])

SUPPORTED_EXTENSIONS = {".pdf", ".jpg", ".jpeg", ".png"}


class LayoutLMAnalyzeRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "tasks": ["entities", "qa", "embeddings"],
                "questions": ["What is the invoice number?", "What is the total amount?"],
                "max_pages": 5,
                "top_k": 1,
                "include_embedding_vector": False,
            }
        }
    )

    tasks: list[Literal["entities", "qa", "embeddings"]] = Field(
        default=["entities", "embeddings"]
    )
    questions: Optional[list[str]] = None
    max_pages: int = 5
    top_k: int = 1
    include_embedding_vector: bool = False
    confidence_threshold: Optional[float] = None


class LayoutLMQARequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "questions": ["What is the invoice number?", "What is the total amount?"],
                "max_pages": 5,
                "top_k": 1,
            }
        }
    )

    questions: Optional[list[str]] = None
    fields: Optional[list[str]] = Field(
        default=None,
        description="Optional field names converted to 'What is the <field>?'",
    )
    max_pages: int = 5
    top_k: int = 1
    confidence_threshold: Optional[float] = None


def _resolve_uploaded_document(filename: str):
    return ensure_local_file(
        filename=filename,
        allowed_extensions=SUPPORTED_EXTENSIONS,
        unsupported_detail="LayoutLM supports PDF, JPG, and PNG files only",
    )


@router.post("/analyze/{filename}")
def layoutlm_analyze(filename: str, request: Optional[LayoutLMAnalyzeRequest] = None):
    doc_path = _resolve_uploaded_document(filename)
    req = request or LayoutLMAnalyzeRequest()
    threshold = (
        req.confidence_threshold
        if req.confidence_threshold is not None
        else get_threshold()
    )

    try:
        result = analyze_document(
            file_path=str(doc_path),
            tasks=req.tasks,
            questions=req.questions,
            max_pages=req.max_pages,
            top_k=req.top_k,
            include_embedding_vector=req.include_embedding_vector,
        )
        scoring = score_layoutlm_prediction(result, mode="layoutlm", threshold=threshold)
        al_summary, labeled_storage = evaluate_and_route(
            filename=filename,
            local_path=doc_path,
            model_type="layoutlm",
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


@router.post("/entities/{filename}")
def layoutlm_entities(
    filename: str,
    max_pages: int = 5,
    confidence_threshold: Optional[float] = None,
):
    doc_path = _resolve_uploaded_document(filename)
    threshold = confidence_threshold if confidence_threshold is not None else get_threshold()

    try:
        result = predict_entities(str(doc_path), max_pages=max_pages)
        scoring = score_layoutlm_prediction(
            result, mode="layoutlm_entities", threshold=threshold
        )
        al_summary, labeled_storage = evaluate_and_route(
            filename=filename,
            local_path=doc_path,
            model_type="layoutlm_entities",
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
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(exc))


@router.post("/qa/{filename}")
def layoutlm_qa(filename: str, request: LayoutLMQARequest):
    doc_path = _resolve_uploaded_document(filename)
    questions = list(request.questions or [])
    if request.fields:
        questions.extend(
            f"What is the {field.strip()}?" for field in request.fields if field.strip()
        )

    if not questions:
        raise HTTPException(
            status_code=400,
            detail="Provide 'questions' or 'fields' for Document QA",
        )

    threshold = (
        request.confidence_threshold
        if request.confidence_threshold is not None
        else get_threshold()
    )

    try:
        result = answer_questions(
            file_path=str(doc_path),
            questions=questions,
            max_pages=request.max_pages,
            top_k=request.top_k,
        )
        scoring = score_layoutlm_prediction(result, mode="layoutlm_qa", threshold=threshold)
        al_summary, labeled_storage = evaluate_and_route(
            filename=filename,
            local_path=doc_path,
            model_type="layoutlm_qa",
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


@router.post("/embeddings/{filename}")
def layoutlm_embeddings(
    filename: str,
    max_pages: int = 5,
    include_vector: bool = False,
):
    doc_path = _resolve_uploaded_document(filename)
    try:
        result = extract_embeddings(
            file_path=str(doc_path),
            max_pages=max_pages,
            include_vector=include_vector,
        )
        return {"filename": filename, **result}
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(exc))

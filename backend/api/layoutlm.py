import traceback
from pathlib import Path
from typing import Literal, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from backend.models.layoutlm_model import (
    analyze_document,
    answer_questions,
    extract_embeddings,
    predict_entities,
)

router = APIRouter(prefix="/layoutlm", tags=["LayoutLM"])

UPLOAD_DIR = Path("data/uploads")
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


def _resolve_uploaded_document(filename: str) -> Path:
    doc_path = UPLOAD_DIR / filename
    if not doc_path.is_file():
        raise HTTPException(status_code=404, detail="File not found")
    if doc_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=415,
            detail="LayoutLM supports PDF, JPG, and PNG files only",
        )
    return doc_path


@router.post("/analyze/{filename}")
def layoutlm_analyze(filename: str, request: Optional[LayoutLMAnalyzeRequest] = None):
    doc_path = _resolve_uploaded_document(filename)
    req = request or LayoutLMAnalyzeRequest()

    try:
        result = analyze_document(
            file_path=str(doc_path),
            tasks=req.tasks,
            questions=req.questions,
            max_pages=req.max_pages,
            top_k=req.top_k,
            include_embedding_vector=req.include_embedding_vector,
        )
        return {"filename": filename, **result}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(exc))


@router.post("/entities/{filename}")
def layoutlm_entities(filename: str, max_pages: int = 5):
    doc_path = _resolve_uploaded_document(filename)
    try:
        result = predict_entities(str(doc_path), max_pages=max_pages)
        return {"filename": filename, **result}
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(exc))


@router.post("/qa/{filename}")
def layoutlm_qa(filename: str, request: LayoutLMQARequest):
    doc_path = _resolve_uploaded_document(filename)
    questions = list(request.questions or [])
    if request.fields:
        questions.extend(f"What is the {field.strip()}?" for field in request.fields if field.strip())

    if not questions:
        raise HTTPException(
            status_code=400,
            detail="Provide 'questions' or 'fields' for Document QA",
        )

    try:
        result = answer_questions(
            file_path=str(doc_path),
            questions=questions,
            max_pages=request.max_pages,
            top_k=request.top_k,
        )
        return {"filename": filename, **result}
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

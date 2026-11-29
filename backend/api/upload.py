import uuid
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile

from backend.storage.s3_service import list_raw_files, upload_raw_bytes

router = APIRouter()

ALLOWED_TYPES = {"image/jpeg", "image/png", "application/pdf"}
MAX_SIZE = 100 * 1024 * 1024  # 100 MB


@router.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(
            status_code=415,
            detail="Only JPG, PNG or PDF allowed",
        )

    contents = await file.read()

    if len(contents) > MAX_SIZE:
        raise HTTPException(
            status_code=413,
            detail="File too large (max 100 MB)",
        )

    ext = Path(file.filename or "").suffix.lower()
    saved_name = f"{uuid.uuid4().hex}{ext}"

    s3_raw = upload_raw_bytes(
        filename=saved_name,
        contents=contents,
        content_type=file.content_type,
    )

    response = {
        "original_filename": file.filename,
        "saved_as": saved_name,
        "content_type": file.content_type,
        "size_bytes": len(contents),
        "storage": "s3" if s3_raw else "local",
        "message": "File uploaded successfully",
    }
    if s3_raw:
        response["s3_raw"] = s3_raw
    return response


@router.get("/files")
def get_uploaded_files():
    return list_raw_files()


import uuid
from datetime import datetime
from pathlib import Path
from typing import List

from fastapi import APIRouter, UploadFile, File, HTTPException

router = APIRouter()

UPLOAD_DIR = Path("data/uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_TYPES = {"image/jpeg", "image/png", "application/pdf"}
MAX_SIZE = 100 * 1024 * 1024  # 100 MB


@router.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(
            status_code=415,
            detail="Only JPG, PNG or PDF allowed"
        )

    contents = await file.read()

    if len(contents) > MAX_SIZE:
        raise HTTPException(
            status_code=413,
            detail="File too large (max 100 MB)"
        )

    ext = Path(file.filename).suffix.lower()
    saved_name = f"{uuid.uuid4().hex}{ext}"

    (UPLOAD_DIR / saved_name).write_bytes(contents)

    return {
        "original_filename": file.filename,
        "saved_as": saved_name,
        "content_type": file.content_type,
        "size_bytes": len(contents),
        "message": "File uploaded successfully"
    }


@router.get("/files")
def get_uploaded_files():
    files = []

    for file_path in UPLOAD_DIR.iterdir():
        if not file_path.is_file():
            continue

        try:
            stat = file_path.stat()
        except FileNotFoundError:
            continue

        files.append({
            "filename": file_path.name,
            "size_bytes": stat.st_size,
            "uploaded_at": datetime.fromtimestamp(
                stat.st_mtime
            ).isoformat(timespec="seconds")
        })

    files.sort(
        key=lambda f: f["uploaded_at"],
        reverse=True
    )

    return {
        "total_files": len(files),
        "total_size_bytes": sum(f["size_bytes"] for f in files),
        "files": files
    }


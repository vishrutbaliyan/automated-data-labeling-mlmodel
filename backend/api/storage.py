from typing import Optional

from fastapi import APIRouter

from backend.storage.s3_service import get_labeled_files, get_storage_status

router = APIRouter(prefix="/storage", tags=["Storage"])


@router.get("/status")
def storage_status(check_connection: bool = False):
    return get_storage_status(check_connection=check_connection)


@router.get("/labeled")
def list_labeled_outputs(prefix: Optional[str] = None):
    return get_labeled_files(prefix_filter=prefix)

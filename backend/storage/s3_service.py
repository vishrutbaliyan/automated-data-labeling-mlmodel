from datetime import datetime, timezone
import json
import mimetypes
import os
from pathlib import Path
import re
from typing import Optional

import boto3
from botocore.exceptions import BotoCoreError, ClientError
from dotenv import load_dotenv
from fastapi import HTTPException

load_dotenv()

UPLOAD_DIR = Path("data/uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

LOCAL_OUTPUT_DIR = Path("outputs")


def _clean_prefix(prefix: str) -> str:
    stripped = prefix.strip().strip("/")
    return f"{stripped}/" if stripped else ""


def _get_config() -> dict:
    load_dotenv(override=False)
    return {
        "aws_access_key_id": os.getenv("AWS_ACCESS_KEY_ID", "").strip() or None,
        "aws_secret_access_key": os.getenv("AWS_SECRET_ACCESS_KEY", "").strip() or None,
        "region_name": os.getenv("AWS_REGION", "ap-south-1").strip() or "ap-south-1",
        "endpoint_url": os.getenv("AWS_S3_ENDPOINT_URL", "").strip() or None,
        "raw_bucket": os.getenv("S3_RAW_BUCKET", "").strip(),
        "labeled_bucket": os.getenv("S3_LABELED_BUCKET", "").strip(),
        "raw_prefix": _clean_prefix(os.getenv("S3_RAW_PREFIX", "raw/")),
        "labeled_prefix": _clean_prefix(os.getenv("S3_LABELED_PREFIX", "labeled/")),
    }


def is_s3_configured() -> bool:
    cfg = _get_config()
    return bool(cfg["raw_bucket"] and cfg["labeled_bucket"])


def _get_s3_client():
    cfg = _get_config()
    kwargs: dict = {"region_name": cfg["region_name"]}
    if cfg["endpoint_url"]:
        kwargs["endpoint_url"] = cfg["endpoint_url"]
    if cfg["aws_access_key_id"] and cfg["aws_secret_access_key"]:
        kwargs["aws_access_key_id"] = cfg["aws_access_key_id"]
        kwargs["aws_secret_access_key"] = cfg["aws_secret_access_key"]
    return boto3.client("s3", **kwargs), cfg


def _raw_key(cfg: dict, filename: str) -> str:
    return f"{cfg['raw_prefix']}{filename}"


def _sanitize_label(label: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", label.strip().lower()).strip("_")
    return slug or "unlabeled"


def _safe_filename(filename: str) -> str:
    clean = Path(filename).name
    if not clean or clean in {".", ".."} or clean != filename:
        raise HTTPException(status_code=400, detail="Invalid filename")
    return clean


def _guess_content_type(path: Path) -> str:
    guessed, _ = mimetypes.guess_type(path.name)
    return guessed or "application/octet-stream"


def upload_raw_bytes(
    filename: str,
    contents: bytes,
    content_type: Optional[str] = None,
) -> Optional[dict]:
    """Save raw upload to local cache and, when configured, upload to S3_RAW_BUCKET."""
    safe_name = _safe_filename(filename)
    local_path = UPLOAD_DIR / safe_name
    local_path.write_bytes(contents)

    if not is_s3_configured():
        return None

    client, cfg = _get_s3_client()
    key = _raw_key(cfg, safe_name)
    put_kwargs: dict = {
        "Bucket": cfg["raw_bucket"],
        "Key": key,
        "Body": contents,
    }
    if content_type:
        put_kwargs["ContentType"] = content_type

    try:
        client.put_object(**put_kwargs)
    except (BotoCoreError, ClientError) as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Failed to upload raw file to S3: {exc}",
        )

    return {
        "bucket": cfg["raw_bucket"],
        "key": key,
        "s3_uri": f"s3://{cfg['raw_bucket']}/{key}",
    }


def list_raw_files() -> dict:
    """List raw files from S3_RAW_BUCKET when configured, else from local cache."""
    if not is_s3_configured():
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
                "uploaded_at": datetime.fromtimestamp(stat.st_mtime).isoformat(
                    timespec="seconds"
                ),
            })
        files.sort(key=lambda item: item["uploaded_at"], reverse=True)
        return {
            "storage": "local",
            "total_files": len(files),
            "total_size_bytes": sum(f["size_bytes"] for f in files),
            "files": files,
        }

    client, cfg = _get_s3_client()
    prefix = cfg["raw_prefix"]
    files = []

    try:
        paginator = client.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=cfg["raw_bucket"], Prefix=prefix):
            for obj in page.get("Contents", []):
                key = obj["Key"]
                if key.endswith("/"):
                    continue
                name = key[len(prefix) :] if prefix and key.startswith(prefix) else key
                files.append({
                    "filename": name,
                    "s3_key": key,
                    "s3_uri": f"s3://{cfg['raw_bucket']}/{key}",
                    "size_bytes": obj["Size"],
                    "uploaded_at": obj["LastModified"].isoformat(timespec="seconds"),
                })
    except (BotoCoreError, ClientError) as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Failed to list raw files from S3: {exc}",
        )

    files.sort(key=lambda item: item["uploaded_at"], reverse=True)
    return {
        "storage": "s3",
        "bucket": cfg["raw_bucket"],
        "total_files": len(files),
        "total_size_bytes": sum(f["size_bytes"] for f in files),
        "files": files,
    }


def ensure_local_file(
    filename: str,
    allowed_extensions: set[str],
    unsupported_detail: str,
) -> Path:
    """Resolve file locally or download it from S3_RAW_BUCKET into local cache."""
    safe_name = _safe_filename(filename)
    local_path = UPLOAD_DIR / safe_name

    if not local_path.is_file():
        if not is_s3_configured():
            raise HTTPException(status_code=404, detail="File not found")

        client, cfg = _get_s3_client()
        key = _raw_key(cfg, safe_name)
        try:
            client.download_file(cfg["raw_bucket"], key, str(local_path))
        except ClientError as exc:
            code = exc.response.get("Error", {}).get("Code", "")
            if code in {"404", "NoSuchKey", "NotFound"}:
                raise HTTPException(
                    status_code=404,
                    detail="File not found in local cache or S3 raw bucket",
                )
            raise HTTPException(
                status_code=502,
                detail=f"Failed to fetch raw file from S3: {exc}",
            )
        except BotoCoreError as exc:
            raise HTTPException(
                status_code=502,
                detail=f"Failed to fetch raw file from S3: {exc}",
            )

    if local_path.suffix.lower() not in allowed_extensions:
        raise HTTPException(status_code=415, detail=unsupported_detail)

    return local_path


def _s3_object_exists(client, bucket: str, key: str) -> bool:
    try:
        client.head_object(Bucket=bucket, Key=key)
        return True
    except ClientError:
        return False


def save_labeled_output(
    filename: str,
    local_path: Path,
    model_name: str,
    payload: dict,
    primary_label: Optional[str] = None,
) -> dict:
    """Persist structured annotation JSON + labeled asset into S3_LABELED_BUCKET (or outputs/)."""
    safe_name = _safe_filename(filename)
    stem = Path(safe_name).stem
    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")

    if not is_s3_configured():
        out_dir = LOCAL_OUTPUT_DIR / model_name
        out_dir.mkdir(parents=True, exist_ok=True)
        out_file = out_dir / f"{stem}.json"
        record = {
            "filename": safe_name,
            "model": model_name,
            "labeled_at": timestamp,
            "primary_label": primary_label,
            "result": payload,
        }
        out_file.write_text(json.dumps(record, indent=2), encoding="utf-8")
        return {
            "storage": "local",
            "annotation_path": str(out_file).replace("\\", "/"),
        }

    client, cfg = _get_s3_client()
    raw_bucket = cfg["raw_bucket"]
    labeled_bucket = cfg["labeled_bucket"]
    raw_key = _raw_key(cfg, safe_name)
    labeled_prefix = cfg["labeled_prefix"]

    annotation_key = f"{labeled_prefix}annotations/{model_name}/{stem}.json"
    if primary_label:
        label_slug = _sanitize_label(primary_label)
        asset_key = f"{labeled_prefix}{model_name}/{label_slug}/{safe_name}"
    else:
        asset_key = f"{labeled_prefix}{model_name}/{safe_name}"

    record = {
        "filename": safe_name,
        "model": model_name,
        "labeled_at": timestamp,
        "primary_label": primary_label,
        "source": {
            "bucket": raw_bucket,
            "key": raw_key,
            "s3_uri": f"s3://{raw_bucket}/{raw_key}",
        },
        "labeled_asset": {
            "bucket": labeled_bucket,
            "key": asset_key,
            "s3_uri": f"s3://{labeled_bucket}/{asset_key}",
        },
        "result": payload,
    }

    try:
        # Copy raw object server-side if present in S3_RAW_BUCKET; otherwise upload local file
        if _s3_object_exists(client, raw_bucket, raw_key):
            client.copy_object(
                Bucket=labeled_bucket,
                Key=asset_key,
                CopySource={"Bucket": raw_bucket, "Key": raw_key},
            )
        else:
            client.upload_file(
                str(local_path),
                labeled_bucket,
                asset_key,
                ExtraArgs={"ContentType": _guess_content_type(local_path)},
            )

        client.put_object(
            Bucket=labeled_bucket,
            Key=annotation_key,
            Body=json.dumps(record, indent=2).encode("utf-8"),
            ContentType="application/json",
        )
    except (BotoCoreError, ClientError) as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Failed to save labeled output to S3: {exc}",
        )

    return {
        "storage": "s3",
        "bucket": labeled_bucket,
        "annotation_key": annotation_key,
        "annotation_s3_uri": f"s3://{labeled_bucket}/{annotation_key}",
        "asset_key": asset_key,
        "asset_s3_uri": f"s3://{labeled_bucket}/{asset_key}",
    }


def get_labeled_files(prefix_filter: Optional[str] = None) -> dict:
    """List labeled outputs in S3_LABELED_BUCKET (or local outputs/ fallback)."""
    if not is_s3_configured():
        items = []
        if LOCAL_OUTPUT_DIR.exists():
            for path in LOCAL_OUTPUT_DIR.rglob("*.json"):
                rel = str(path.relative_to(LOCAL_OUTPUT_DIR)).replace("\\", "/")
                if prefix_filter and not rel.startswith(prefix_filter):
                    continue
                stat = path.stat()
                items.append({
                    "key": rel,
                    "size_bytes": stat.st_size,
                    "last_modified": datetime.fromtimestamp(stat.st_mtime).isoformat(
                        timespec="seconds"
                    ),
                })
        items.sort(key=lambda x: x["last_modified"], reverse=True)
        return {"storage": "local", "total_objects": len(items), "objects": items}

    client, cfg = _get_s3_client()
    prefix = cfg["labeled_prefix"]
    if prefix_filter:
        prefix = f"{prefix}{prefix_filter.lstrip('/')}"

    items = []
    try:
        paginator = client.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=cfg["labeled_bucket"], Prefix=prefix):
            for obj in page.get("Contents", []):
                key = obj["Key"]
                if key.endswith("/"):
                    continue
                items.append({
                    "key": key,
                    "s3_uri": f"s3://{cfg['labeled_bucket']}/{key}",
                    "size_bytes": obj["Size"],
                    "last_modified": obj["LastModified"].isoformat(timespec="seconds"),
                })
    except (BotoCoreError, ClientError) as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Failed to list labeled outputs from S3: {exc}",
        )

    items.sort(key=lambda x: x["last_modified"], reverse=True)
    return {
        "storage": "s3",
        "bucket": cfg["labeled_bucket"],
        "total_objects": len(items),
        "objects": items,
    }


def get_storage_status(check_connection: bool = False) -> dict:
    """Return active storage configuration and optional S3 bucket reachability check."""
    cfg = _get_config()
    configured = is_s3_configured()
    status: dict = {
        "s3_configured": configured,
        "mode": "s3" if configured else "local",
        "region": cfg["region_name"],
        "endpoint_url": cfg["endpoint_url"],
        "raw_bucket": cfg["raw_bucket"] or None,
        "labeled_bucket": cfg["labeled_bucket"] or None,
        "raw_prefix": cfg["raw_prefix"],
        "labeled_prefix": cfg["labeled_prefix"],
        "local_cache_dir": str(UPLOAD_DIR).replace("\\", "/"),
    }

    if check_connection:
        if not configured:
            status["connection"] = {
                "ok": False,
                "detail": "S3_RAW_BUCKET and S3_LABELED_BUCKET are not set",
            }
        else:
            client, _ = _get_s3_client()
            checks = {}
            for name, bucket in (
                ("raw_bucket", cfg["raw_bucket"]),
                ("labeled_bucket", cfg["labeled_bucket"]),
            ):
                try:
                    client.head_bucket(Bucket=bucket)
                    checks[name] = {"bucket": bucket, "accessible": True}
                except (BotoCoreError, ClientError) as exc:
                    checks[name] = {
                        "bucket": bucket,
                        "accessible": False,
                        "error": str(exc),
                    }
            status["connection"] = {
                "ok": all(item["accessible"] for item in checks.values()),
                **checks,
            }

    return status

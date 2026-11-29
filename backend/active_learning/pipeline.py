from pathlib import Path
from typing import Any, Optional

from backend.active_learning.scoring import (
    score_clip_prediction,
    score_layoutlm_prediction,
    score_sam_prediction,
)
from backend.active_learning.store import (
    get_item,
    get_queue,
    get_threshold,
    record_prediction,
    save_human_review,
)
from backend.storage.s3_service import ensure_local_file, save_labeled_output


def evaluate_and_route(
    filename: str,
    local_path: Path,
    model_type: str,
    scoring: dict[str, Any],
    prediction_payload: dict[str, Any],
    predicted_label: Optional[str] = None,
    candidate_labels: Optional[list[str]] = None,
    primary_label_for_s3: Optional[str] = None,
    item_id: Optional[str] = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Record prediction, route weak labels (< threshold) to review queue, or promote to S3."""
    item = record_prediction(
        filename=filename,
        model_type=model_type,
        scoring=scoring,
        prediction_payload=prediction_payload,
        predicted_label=predicted_label,
        candidate_labels=candidate_labels,
        item_id=item_id,
    )

    al_summary = {
        **scoring,
        "review_item_id": item["id"],
    }

    if not scoring["needs_review"]:
        labeled_storage = save_labeled_output(
            filename=filename,
            local_path=local_path,
            model_name=model_type,
            payload={**prediction_payload, "active_learning": al_summary},
            primary_label=primary_label_for_s3,
        )
    else:
        labeled_storage = {
            "status": "held_for_review",
            "review_item_id": item["id"],
            "detail": (
                f"Confidence {scoring['confidence_score']:.4f} is below threshold "
                f"{scoring['confidence_threshold']:.2f}; queued for human review"
            ),
        }

    return al_summary, labeled_storage


def review_and_learn(
    item_id: str,
    action: str = "correct",
    corrected_label: Optional[str] = None,
    corrected_regions: Optional[list[dict[str, Any]]] = None,
    rejected_region_ids: Optional[list[int]] = None,
    corrected_entities: Optional[list[dict[str, Any]]] = None,
    corrected_qa: Optional[list[dict[str, Any]]] = None,
    points: Optional[list[list[float]]] = None,
    point_labels: Optional[list[int]] = None,
    boxes: Optional[list[list[float]]] = None,
    notes: Optional[str] = None,
    auto_retrain: bool = True,
) -> dict[str, Any]:
    """Apply human review/correction, promote verified label to S3, and train the model."""
    item = get_item(item_id)
    if item is None:
        raise KeyError(f"Review item '{item_id}' not found")

    if action not in {"correct", "approve", "reject"}:
        raise ValueError("action must be 'correct', 'approve', or 'reject'")

    filename = item["filename"]
    model_type = item["model_type"]

    ext_set = {".pdf", ".jpg", ".jpeg", ".png"} if model_type.startswith("layoutlm") else {".jpg", ".jpeg", ".png"}
    local_path = ensure_local_file(filename, ext_set, "Unsupported file type for review")

    updated_payload = dict(item["prediction_payload"])

    # For SAM / SAM+CLIP: if user supplies corrective point/box prompts, re-segment immediately
    if model_type in {"sam", "sam_clip"} and (points or boxes):
        from backend.models.sam_model import segment_and_label, segment_with_prompts

        if model_type == "sam_clip" and item.get("candidate_labels"):
            updated_payload = segment_and_label(
                image_path=str(local_path),
                labels=item["candidate_labels"],
                points=points,
                point_labels=point_labels,
                boxes=boxes,
            )
        else:
            updated_payload = segment_with_prompts(
                image_path=str(local_path),
                points=points,
                point_labels=point_labels,
                boxes=boxes,
            )

    human_correction = {
        "action": action,
        "corrected_label": corrected_label,
        "corrected_regions": corrected_regions,
        "rejected_region_ids": rejected_region_ids,
        "corrected_entities": corrected_entities,
        "corrected_qa": corrected_qa,
        "points": points,
        "boxes": boxes,
        "notes": notes,
    }

    final_status = "approved" if action == "approve" else "corrected"
    updated_item = save_human_review(
        item_id=item_id,
        status=final_status,
        human_correction=human_correction,
    )

    primary_label = corrected_label or item.get("predicted_label")
    s3_result_payload = {
        **updated_payload,
        "review_status": final_status,
        "human_correction": human_correction,
    }

    labeled_storage = save_labeled_output(
        filename=filename,
        local_path=local_path,
        model_name=model_type,
        payload=s3_result_payload,
        primary_label=primary_label if model_type in {"clip", "sam_clip"} else None,
    )

    training_result = None
    if auto_retrain:
        from backend.active_learning.learner import train_model

        training_result = train_model(model_type)

    return {
        "item": updated_item,
        "labeled_storage": labeled_storage,
        "training": training_result,
    }


def rescore_pending_items(
    model_type: Optional[str] = None,
    confidence_threshold: Optional[float] = None,
    limit: int = 50,
) -> dict[str, Any]:
    """Re-run inference on pending review items using updated Active Learning models."""
    threshold = confidence_threshold if confidence_threshold is not None else get_threshold()
    pending = get_queue(status="pending_review", model_type=model_type, limit=limit)

    promoted = 0
    still_pending = 0
    details = []

    for item in pending:
        mtype = item["model_type"]
        fname = item["filename"]
        ext_set = {".pdf", ".jpg", ".jpeg", ".png"} if mtype.startswith("layoutlm") else {".jpg", ".jpeg", ".png"}

        try:
            local_path = ensure_local_file(fname, ext_set, "Unsupported file type")
        except Exception as exc:
            details.append({"id": item["id"], "filename": fname, "error": str(exc)})
            continue

        if mtype == "clip":
            from backend.models.clip_model import predict_image

            labels = item.get("candidate_labels") or []
            if not labels:
                continue
            preds = predict_image(str(local_path), labels)
            top_label = preds[0]["label"] if preds else None
            scoring = score_clip_prediction(preds, threshold=threshold)
            al_summary, storage = evaluate_and_route(
                filename=fname,
                local_path=local_path,
                model_type="clip",
                scoring=scoring,
                prediction_payload={"predictions": preds},
                predicted_label=top_label,
                candidate_labels=labels,
                primary_label_for_s3=top_label,
                item_id=item["id"],
            )
        elif mtype == "sam":
            from backend.models.sam_model import segment_auto

            res = segment_auto(str(local_path))
            scoring = score_sam_prediction(res, threshold=threshold, labeled=False)
            al_summary, storage = evaluate_and_route(
                filename=fname,
                local_path=local_path,
                model_type="sam",
                scoring=scoring,
                prediction_payload=res,
                item_id=item["id"],
            )
        elif mtype == "sam_clip":
            from backend.models.sam_model import segment_and_label

            labels = item.get("candidate_labels") or []
            if not labels:
                continue
            res = segment_and_label(str(local_path), labels=labels)
            scoring = score_sam_prediction(res, threshold=threshold, labeled=True)
            regions = res.get("regions", [])
            dominant = max(regions, key=lambda r: r.get("top_score", 0.0)).get("top_label") if regions else None
            al_summary, storage = evaluate_and_route(
                filename=fname,
                local_path=local_path,
                model_type="sam_clip",
                scoring=scoring,
                prediction_payload=res,
                predicted_label=dominant,
                candidate_labels=labels,
                primary_label_for_s3=dominant,
                item_id=item["id"],
            )
        elif mtype == "layoutlm_entities":
            from backend.models.layoutlm_model import predict_entities

            res = predict_entities(str(local_path))
            scoring = score_layoutlm_prediction(res, mode="layoutlm_entities", threshold=threshold)
            al_summary, storage = evaluate_and_route(
                filename=fname,
                local_path=local_path,
                model_type="layoutlm_entities",
                scoring=scoring,
                prediction_payload=res,
                item_id=item["id"],
            )
        elif mtype == "layoutlm_qa":
            from backend.models.layoutlm_model import answer_questions

            questions = [q["question"] for q in (item["prediction_payload"].get("qa_results") or []) if q.get("question")]
            if not questions:
                continue
            res = answer_questions(str(local_path), questions=questions)
            scoring = score_layoutlm_prediction(res, mode="layoutlm_qa", threshold=threshold)
            al_summary, storage = evaluate_and_route(
                filename=fname,
                local_path=local_path,
                model_type="layoutlm_qa",
                scoring=scoring,
                prediction_payload=res,
                item_id=item["id"],
            )
        else:
            from backend.models.layoutlm_model import analyze_document

            qa_items = ((item["prediction_payload"].get("qa") or {}).get("results") or [])
            questions = [q["question"] for q in qa_items if q.get("question")]
            tasks = ["entities", "embeddings"] + (["qa"] if questions else [])
            res = analyze_document(str(local_path), tasks=tasks, questions=questions or None)
            scoring = score_layoutlm_prediction(res, mode="layoutlm", threshold=threshold)
            al_summary, storage = evaluate_and_route(
                filename=fname,
                local_path=local_path,
                model_type="layoutlm",
                scoring=scoring,
                prediction_payload=res,
                item_id=item["id"],
            )

        if al_summary["needs_review"]:
            still_pending += 1
        else:
            promoted += 1

        details.append({
            "id": item["id"],
            "filename": fname,
            "model_type": mtype,
            "previous_confidence": item["confidence_score"],
            "new_confidence": al_summary["confidence_score"],
            "status": al_summary["status"],
            "labeled_storage": storage,
        })

    return {
        "rescored": len(details),
        "promoted_to_labeled": promoted,
        "still_pending": still_pending,
        "items": details,
    }

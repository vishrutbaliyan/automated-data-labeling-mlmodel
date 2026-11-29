import math
from typing import Any, Optional


def _round4(value: float) -> float:
    return round(float(value), 4)


def _normalized_entropy(probs: list[float]) -> float:
    valid = [p for p in probs if p > 0.0]
    if len(valid) <= 1:
        return 0.0
    total = sum(valid)
    norm_probs = [p / total for p in valid]
    raw_entropy = -sum(p * math.log(p) for p in norm_probs)
    max_entropy = math.log(len(norm_probs))
    return raw_entropy / max_entropy if max_entropy > 0 else 0.0


def score_clip_prediction(
    predictions: list[dict[str, Any]],
    threshold: float = 0.80,
) -> dict[str, Any]:
    """Compute confidence, margin, entropy, and review flag for CLIP predictions."""
    if not predictions:
        return {
            "confidence_threshold": _round4(threshold),
            "confidence_score": 0.0,
            "uncertainty_score": 1.0,
            "margin": 0.0,
            "entropy": 1.0,
            "needs_review": True,
            "status": "pending_review",
            "flagged_reasons": ["No candidate predictions returned"],
        }

    scores = sorted((float(item.get("score", 0.0)) for item in predictions), reverse=True)
    top1 = max(0.0, min(1.0, scores[0]))
    top2 = max(0.0, min(1.0, scores[1])) if len(scores) > 1 else 0.0
    margin = max(0.0, top1 - top2)
    entropy = _normalized_entropy(scores)

    needs_review = top1 < threshold
    reasons = []
    if needs_review:
        reasons.append(f"Confidence {top1:.4f} is below threshold {threshold:.2f}")

    return {
        "confidence_threshold": _round4(threshold),
        "confidence_score": _round4(top1),
        "uncertainty_score": _round4(1.0 - top1),
        "margin": _round4(margin),
        "entropy": _round4(entropy),
        "needs_review": needs_review,
        "status": "pending_review" if needs_review else "auto_approved",
        "flagged_reasons": reasons,
    }


def score_sam_prediction(
    sam_result: dict[str, Any],
    threshold: float = 0.80,
    labeled: bool = False,
) -> dict[str, Any]:
    """Compute per-region and overall confidence/uncertainty for SAM or SAM+CLIP."""
    regions = sam_result.get("regions", [])
    if not regions:
        return {
            "confidence_threshold": _round4(threshold),
            "confidence_score": 0.0,
            "uncertainty_score": 1.0,
            "needs_review": True,
            "status": "pending_review",
            "flagged_region_ids": [],
            "flagged_reasons": ["No segmentation regions detected"],
        }

    region_confidences: list[float] = []
    flagged_region_ids: list[int] = []

    for region in regions:
        iou = float(region.get("iou_score", 0.0))
        mask_conf = float(region.get("mask_confidence", iou))
        seg_conf = min(iou, mask_conf)

        if labeled and "top_score" in region:
            cls_conf = float(region.get("top_score", 0.0))
            preds = region.get("predictions", [])
            cls_scores = [float(p.get("score", 0.0)) for p in preds]
            margin = (
                max(0.0, cls_scores[0] - cls_scores[1])
                if len(cls_scores) > 1
                else cls_conf
            )
            combined = min(seg_conf, cls_conf)
            region["margin"] = _round4(margin)
            region["entropy"] = _round4(_normalized_entropy(cls_scores))
        else:
            combined = seg_conf

        region_needs_review = combined < threshold
        region["confidence_score"] = _round4(combined)
        region["uncertainty_score"] = _round4(1.0 - combined)
        region["needs_review"] = region_needs_review

        region_confidences.append(combined)
        if region_needs_review:
            flagged_region_ids.append(int(region.get("region_id", len(region_confidences) - 1)))

    min_conf = min(region_confidences)
    mean_conf = sum(region_confidences) / len(region_confidences)
    needs_review = len(flagged_region_ids) > 0

    reasons = []
    if needs_review:
        reasons.append(
            f"{len(flagged_region_ids)}/{len(regions)} region(s) below threshold {threshold:.2f} "
            f"(min={min_conf:.4f})"
        )

    return {
        "confidence_threshold": _round4(threshold),
        "confidence_score": _round4(min_conf),
        "mean_region_confidence": _round4(mean_conf),
        "uncertainty_score": _round4(1.0 - min_conf),
        "needs_review": needs_review,
        "status": "pending_review" if needs_review else "auto_approved",
        "flagged_region_ids": flagged_region_ids,
        "flagged_reasons": reasons,
    }


def score_layoutlm_prediction(
    result: dict[str, Any],
    mode: str = "layoutlm",
    threshold: float = 0.80,
) -> dict[str, Any]:
    """Compute confidence/uncertainty across LayoutLM entities and Document QA outputs."""
    scores: list[float] = []
    reasons: list[str] = []
    weak_entities = 0
    weak_qa = 0

    # Extract entity pages whether top-level (predict_entities) or nested (analyze_document)
    entity_pages: Optional[list[dict]] = None
    if mode == "layoutlm_entities" or ("pages" in result and "entities" not in result):
        entity_pages = result.get("pages", [])
    elif isinstance(result.get("entities"), dict):
        entity_pages = result["entities"].get("pages", [])

    if entity_pages is not None:
        for page in entity_pages:
            entities = page.get("entities", [])
            for ent in entities:
                ent_score = float(ent.get("score", 0.0))
                ent["needs_review"] = ent_score < threshold
                scores.append(ent_score)
                if ent["needs_review"]:
                    weak_entities += 1
            if not entities and "mean_confidence" in page:
                scores.append(float(page.get("mean_confidence", 0.0)))

    # Extract QA results whether top-level (answer_questions) or nested (analyze_document)
    qa_items: Optional[list[dict]] = None
    if mode == "layoutlm_qa" or "qa_results" in result:
        qa_items = result.get("qa_results", [])
    elif isinstance(result.get("qa"), dict):
        qa_items = result["qa"].get("results", [])

    if qa_items is not None:
        for item in qa_items:
            best = item.get("best_answer")
            if not best:
                item["needs_review"] = True
                scores.append(0.0)
                weak_qa += 1
                continue
            qa_score = float(best.get("score", 0.0))
            item["needs_review"] = qa_score < threshold
            scores.append(qa_score)
            if item["needs_review"]:
                weak_qa += 1

    if not scores:
        return {
            "confidence_threshold": _round4(threshold),
            "confidence_score": 0.0,
            "uncertainty_score": 1.0,
            "needs_review": True,
            "status": "pending_review",
            "flagged_reasons": ["No LayoutLM entities or QA answers extracted"],
        }

    min_conf = min(scores)
    mean_conf = sum(scores) / len(scores)
    needs_review = (min_conf < threshold) or (weak_entities > 0) or (weak_qa > 0)

    if weak_entities > 0:
        reasons.append(f"{weak_entities} entity span(s) below threshold {threshold:.2f}")
    if weak_qa > 0:
        reasons.append(f"{weak_qa} QA answer(s) below threshold {threshold:.2f}")
    if not reasons and needs_review:
        reasons.append(f"Minimum confidence {min_conf:.4f} below threshold {threshold:.2f}")

    return {
        "confidence_threshold": _round4(threshold),
        "confidence_score": _round4(min_conf),
        "mean_confidence": _round4(mean_conf),
        "uncertainty_score": _round4(1.0 - min_conf),
        "needs_review": needs_review,
        "status": "pending_review" if needs_review else "auto_approved",
        "weak_entities": weak_entities,
        "weak_qa_answers": weak_qa,
        "flagged_reasons": reasons,
    }

from functools import lru_cache
import json
from pathlib import Path
from typing import Any, Optional

from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

from backend.active_learning.store import (
    AL_DATA_DIR,
    get_feedback_items,
    mark_items_trained,
    record_training_run,
)
from backend.storage.s3_service import UPLOAD_DIR

CLIP_ADAPTER_PATH = AL_DATA_DIR / "clip_adapter.pt"
SAM_CALIBRATOR_PATH = AL_DATA_DIR / "sam_calibrator.pt"
LAYOUTLM_MEMORY_PATH = AL_DATA_DIR / "layoutlm_memory.json"
LAYOUTLM_ADAPTER_PATH = AL_DATA_DIR / "layoutlm_adapter.pt"


def _norm_label(label: str) -> str:
    return label.strip().lower()


def _resolve_cached_path(filename: str) -> Optional[Path]:
    path = UPLOAD_DIR / Path(filename).name
    return path if path.is_file() else None


def _train_linear_and_prototypes(
    embeddings: torch.Tensor,
    labels: list[str],
    steps: int = 120,
    lr: float = 0.08,
) -> dict[str, Any]:
    """Fit L2-normalized class prototypes and a lightweight linear head on embeddings."""
    unique_labels = sorted(set(labels))
    label_to_idx = {lbl: idx for idx, lbl in enumerate(unique_labels)}
    targets = torch.tensor([label_to_idx[lbl] for lbl in labels], dtype=torch.long)

    embed_dim = embeddings.shape[1]
    num_classes = len(unique_labels)

    prototypes = torch.zeros(num_classes, embed_dim, dtype=torch.float32)
    class_counts: dict[str, int] = {}
    for lbl, idx in label_to_idx.items():
        mask = targets == idx
        class_counts[lbl] = int(mask.sum().item())
        proto = embeddings[mask].mean(dim=0)
        prototypes[idx] = F.normalize(proto, p=2, dim=-1)

    linear_weight: Optional[torch.Tensor] = None
    linear_bias: Optional[torch.Tensor] = None
    train_acc = 1.0

    if num_classes >= 2:
        head = nn.Linear(embed_dim, num_classes)
        with torch.no_grad():
            head.weight.copy_(prototypes)
            head.bias.zero_()

        optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-2)
        criterion = nn.CrossEntropyLoss()

        head.train()
        for _ in range(steps):
            optimizer.zero_grad()
            logits = head(embeddings)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()

        head.eval()
        with torch.no_grad():
            preds = head(embeddings).argmax(dim=-1)
            train_acc = float((preds == targets).float().mean().item())
            linear_weight = head.weight.detach().cpu()
            linear_bias = head.bias.detach().cpu()

    return {
        "classes": unique_labels,
        "class_counts": class_counts,
        "prototypes": prototypes.cpu(),
        "linear_weight": linear_weight,
        "linear_bias": linear_bias,
        "train_accuracy": round(train_acc, 4),
    }


@lru_cache(maxsize=1)
def _load_clip_adapter() -> Optional[dict[str, Any]]:
    if not CLIP_ADAPTER_PATH.is_file():
        return None
    return torch.load(CLIP_ADAPTER_PATH, map_location="cpu", weights_only=True)


def clear_learner_caches() -> None:
    _load_clip_adapter.cache_clear()
    _load_sam_calibrator.cache_clear()
    _load_layoutlm_memory.cache_clear()
    _load_layoutlm_adapter.cache_clear()


def apply_clip_adapter(
    embeddings: torch.Tensor,
    zero_shot_probs: torch.Tensor,
    labels: list[str],
) -> torch.Tensor:
    """Blend zero-shot CLIP probabilities with learned Active Learning adapter scores."""
    adapter = _load_clip_adapter()
    if adapter is None or not labels:
        return zero_shot_probs

    learned_classes: list[str] = adapter["classes"]
    class_index = {_norm_label(c): i for i, c in enumerate(learned_classes)}
    matched_cols = [class_index.get(_norm_label(lbl)) for lbl in labels]

    if not any(idx is not None for idx in matched_cols):
        return zero_shot_probs

    emb = embeddings.detach().cpu().float()
    prototypes: torch.Tensor = adapter["prototypes"].float()
    class_counts: dict[str, int] = adapter["class_counts"]

    # Cosine similarity logits (scaled temperature) against learned prototypes
    proto_logits = (emb @ prototypes.T) * 12.0
    if adapter.get("linear_weight") is not None and adapter.get("linear_bias") is not None:
        lin_logits = emb @ adapter["linear_weight"].float().T + adapter["linear_bias"].float()
        full_logits = 0.5 * proto_logits + 0.5 * lin_logits
    else:
        full_logits = proto_logits

    # Extract scores only for the requested candidate labels
    zs = zero_shot_probs.detach().cpu().float()
    blended = zs.clone()

    # Build adapter probability distribution over the matched candidate labels
    cand_logits = torch.full_like(zs, fill_value=-1e9)
    matched_mask = torch.zeros(len(labels), dtype=torch.bool)
    max_support = 0
    for col_idx, learned_idx in enumerate(matched_cols):
        if learned_idx is not None:
            cand_logits[:, col_idx] = full_logits[:, learned_idx]
            matched_mask[col_idx] = True
            lbl_name = learned_classes[learned_idx]
            max_support = max(max_support, int(class_counts.get(lbl_name, 1)))

    if matched_mask.sum().item() >= 2:
        al_probs = torch.softmax(cand_logits, dim=-1)
    else:
        # Single known class: boost proportionally via sigmoid similarity
        al_probs = torch.zeros_like(zs)
        for col_idx, learned_idx in enumerate(matched_cols):
            if learned_idx is not None:
                sim = (emb @ prototypes[learned_idx]).clamp(-1.0, 1.0)
                al_probs[:, col_idx] = torch.sigmoid((sim - 0.55) * 8.0)
        rem = (1.0 - al_probs.sum(dim=-1, keepdim=True)).clamp(min=0.0)
        unmatched = (~matched_mask).float().unsqueeze(0)
        unmatched_zs = zs * unmatched
        denom = unmatched_zs.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        al_probs = al_probs + rem * (unmatched_zs / denom)

    # Blend weight grows with accumulated human feedback (0.45 -> 0.75)
    alpha = min(0.75, 0.35 + 0.10 * max_support)
    blended = (1.0 - alpha) * zs + alpha * al_probs
    blended = blended / blended.sum(dim=-1, keepdim=True).clamp(min=1e-8)
    return blended.to(zero_shot_probs.device)


def train_clip_from_feedback() -> dict[str, Any]:
    """Train CLIP Active Learning adapter from all human-verified CLIP & SAM+CLIP items."""
    from backend.models.clip_model import extract_image_embeddings

    items = get_feedback_items(("clip", "sam_clip"))
    if not items:
        return {"trained": False, "reason": "No verified CLIP or SAM+CLIP feedback items yet"}

    crops: list[Image.Image] = []
    labels: list[str] = []
    used_ids: list[str] = []

    for item in items:
        path = _resolve_cached_path(item["filename"])
        if path is None:
            continue
        correction = item.get("human_correction") or {}

        try:
            image = Image.open(path).convert("RGB")
        except Exception:
            continue

        if item["model_type"] == "clip":
            label = correction.get("corrected_label") or item.get("predicted_label")
            if label:
                crops.append(image)
                labels.append(str(label).strip())
                used_ids.append(item["id"])
        else:
            # sam_clip: learn from region-level corrections or dominant label
            region_corrections = correction.get("corrected_regions") or []
            pred_regions = (item.get("prediction_payload") or {}).get("regions", [])
            region_by_id = {r.get("region_id"): r for r in pred_regions}

            added_any = False
            for rc in region_corrections:
                lbl = rc.get("corrected_label") or rc.get("top_label")
                bbox = rc.get("bbox") or (region_by_id.get(rc.get("region_id")) or {}).get("bbox")
                if lbl and bbox and len(bbox) == 4:
                    x1, y1, x2, y2 = [int(v) for v in bbox]
                    crops.append(image.crop((max(0, x1), max(0, y1), x2 + 1, y2 + 1)))
                    labels.append(str(lbl).strip())
                    added_any = True

            if not added_any:
                fallback_lbl = correction.get("corrected_label") or item.get("predicted_label")
                if fallback_lbl and pred_regions and pred_regions[0].get("bbox"):
                    x1, y1, x2, y2 = [int(v) for v in pred_regions[0]["bbox"]]
                    crops.append(image.crop((max(0, x1), max(0, y1), x2 + 1, y2 + 1)))
                    labels.append(str(fallback_lbl).strip())
                    added_any = True

            if added_any:
                used_ids.append(item["id"])

    if not crops:
        return {"trained": False, "reason": "No valid images/crops found for verified feedback"}

    embeddings = extract_image_embeddings(crops).cpu().float()
    state = _train_linear_and_prototypes(embeddings, labels)
    torch.save(state, CLIP_ADAPTER_PATH)
    mark_items_trained(used_ids)
    clear_learner_caches()

    run = record_training_run(
        model_type="clip",
        samples_used=len(crops),
        classes=state["classes"],
        metrics={
            "train_accuracy": state["train_accuracy"],
            "class_counts": state["class_counts"],
        },
        artifact_path=str(CLIP_ADAPTER_PATH).replace("\\", "/"),
    )
    return {"trained": True, **run}


@lru_cache(maxsize=1)
def _load_sam_calibrator() -> Optional[dict[str, Any]]:
    if not SAM_CALIBRATOR_PATH.is_file():
        return None
    return torch.load(SAM_CALIBRATOR_PATH, map_location="cpu", weights_only=True)


def calibrate_sam_regions(regions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Apply learned SAM mask quality calibrator to region scores when available."""
    calibrator = _load_sam_calibrator()
    if calibrator is None or not regions:
        return regions

    weight: torch.Tensor = calibrator["weight"].float()
    bias: torch.Tensor = calibrator["bias"].float()

    feats = []
    for r in regions:
        iou = float(r.get("iou_score", 0.0))
        mask_conf = float(r.get("mask_confidence", iou))
        stab = float(r.get("stability_score", iou))
        area = float(r.get("area_ratio", 0.05))
        feats.append([iou, mask_conf, stab, area])

    x = torch.tensor(feats, dtype=torch.float32)
    with torch.no_grad():
        calibrated = torch.sigmoid(x @ weight.T + bias).squeeze(-1).tolist()
    if isinstance(calibrated, float):
        calibrated = [calibrated]

    for r, cal_score in zip(regions, calibrated):
        raw_iou = float(r.get("iou_score", 0.0))
        r["raw_iou_score"] = round(raw_iou, 4)
        r["calibrated_quality"] = round(float(cal_score), 4)
        r["iou_score"] = round(0.5 * raw_iou + 0.5 * float(cal_score), 4)
    return regions


def train_sam_from_feedback() -> dict[str, Any]:
    """Train SAM mask quality calibrator from accepted/rejected regions in user reviews."""
    items = get_feedback_items(("sam", "sam_clip"))
    if not items:
        return {"trained": False, "reason": "No verified SAM feedback items yet"}

    features: list[list[float]] = []
    targets: list[float] = []
    used_ids: list[str] = []

    for item in items:
        pred_regions = (item.get("prediction_payload") or {}).get("regions", [])
        correction = item.get("human_correction") or {}
        action = correction.get("action", "approve")
        rejected_ids = set(correction.get("rejected_region_ids") or [])
        corrected_map = {
            rc.get("region_id"): rc
            for rc in (correction.get("corrected_regions") or [])
            if rc.get("region_id") is not None
        }

        if not pred_regions:
            continue

        for r in pred_regions:
            rid = r.get("region_id")
            iou = float(r.get("raw_iou_score", r.get("iou_score", 0.0)))
            mask_conf = float(r.get("mask_confidence", iou))
            stab = float(r.get("stability_score", iou))
            area = float(r.get("area_ratio", 0.05))

            is_valid = 1.0
            if rid in rejected_ids:
                is_valid = 0.0
            elif rid in corrected_map and corrected_map[rid].get("valid") is False:
                is_valid = 0.0
            elif action == "reject":
                is_valid = 0.0

            features.append([iou, mask_conf, stab, area])
            targets.append(is_valid)

        used_ids.append(item["id"])

    if not features:
        return {"trained": False, "reason": "No region features available in SAM feedback"}

    x = torch.tensor(features, dtype=torch.float32)
    y = torch.tensor(targets, dtype=torch.float32).unsqueeze(-1)

    model = nn.Linear(4, 1)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[2.0, 2.0, 1.0, 0.0]]))
        model.bias.copy_(torch.tensor([-3.0]))

    optimizer = torch.optim.AdamW(model.parameters(), lr=0.05, weight_decay=1e-2)
    criterion = nn.BCEWithLogitsLoss()

    model.train()
    for _ in range(100):
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        preds = (torch.sigmoid(model(x)) >= 0.5).float()
        acc = float((preds == y).float().mean().item())

    valid_ious = [f[0] for f, t in zip(features, targets) if t >= 0.5]
    recommended_iou = round(min(valid_ious), 4) if valid_ious else 0.85

    torch.save(
        {
            "weight": model.weight.detach().cpu(),
            "bias": model.bias.detach().cpu(),
            "recommended_iou_thresh": recommended_iou,
        },
        SAM_CALIBRATOR_PATH,
    )
    mark_items_trained(used_ids)
    clear_learner_caches()

    run = record_training_run(
        model_type="sam",
        samples_used=len(features),
        classes=["valid_region", "rejected_region"],
        metrics={
            "train_accuracy": round(acc, 4),
            "positive_regions": int(sum(targets)),
            "negative_regions": int(len(targets) - sum(targets)),
            "recommended_iou_thresh": recommended_iou,
        },
        artifact_path=str(SAM_CALIBRATOR_PATH).replace("\\", "/"),
    )
    return {"trained": True, **run}


@lru_cache(maxsize=1)
def _load_layoutlm_memory() -> dict[str, Any]:
    if not LAYOUTLM_MEMORY_PATH.is_file():
        return {"entity_overrides": {}, "qa_overrides": {}}
    return json.loads(LAYOUTLM_MEMORY_PATH.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def _load_layoutlm_adapter() -> Optional[dict[str, Any]]:
    if not LAYOUTLM_ADAPTER_PATH.is_file():
        return None
    return torch.load(LAYOUTLM_ADAPTER_PATH, map_location="cpu", weights_only=True)


def apply_layoutlm_feedback(result: dict[str, Any]) -> dict[str, Any]:
    """Apply learned entity label overrides and QA answer memory to LayoutLM predictions."""
    memory = _load_layoutlm_memory()
    entity_overrides: dict[str, str] = memory.get("entity_overrides", {})
    qa_overrides: dict[str, list[dict[str, Any]]] = memory.get("qa_overrides", {})

    # Entity overrides
    entity_pages = None
    if "pages" in result and "entities" not in result:
        entity_pages = result.get("pages")
    elif isinstance(result.get("entities"), dict):
        entity_pages = result["entities"].get("pages")

    if entity_pages and entity_overrides:
        for page in entity_pages:
            for ent in page.get("entities", []):
                key = str(ent.get("text", "")).strip().lower()
                if key in entity_overrides:
                    ent["original_label"] = ent.get("label")
                    ent["label"] = entity_overrides[key]
                    ent["score"] = max(float(ent.get("score", 0.0)), 0.92)
                    ent["learned_from_feedback"] = True

    # QA overrides (when a corrected answer matches an already-seen document or exact text)
    qa_items = None
    if "qa_results" in result:
        qa_items = result.get("qa_results")
    elif isinstance(result.get("qa"), dict):
        qa_items = result["qa"].get("results")

    if qa_items and qa_overrides:
        for item in qa_items:
            q_key = str(item.get("question", "")).strip().lower()
            if q_key not in qa_overrides:
                continue
            best = item.get("best_answer")
            learned_entries = qa_overrides[q_key]
            if best:
                ans_norm = str(best.get("answer", "")).strip().lower()
                for entry in learned_entries:
                    if entry.get("answer_norm") == ans_norm:
                        best["score"] = max(float(best.get("score", 0.0)), 0.92)
                        best["learned_from_feedback"] = True
                        break

    return result


def train_layoutlm_from_feedback() -> dict[str, Any]:
    """Learn entity/QA overrides and optional document-type embedding classifier from feedback."""
    from backend.models.layoutlm_model import extract_embeddings

    items = get_feedback_items(("layoutlm", "layoutlm_entities", "layoutlm_qa"))
    if not items:
        return {"trained": False, "reason": "No verified LayoutLM feedback items yet"}

    memory = {"entity_overrides": {}, "qa_overrides": {}}
    doc_embeddings: list[torch.Tensor] = []
    doc_labels: list[str] = []
    used_ids: list[str] = []

    for item in items:
        correction = item.get("human_correction") or {}

        for ce in correction.get("corrected_entities") or []:
            text = str(ce.get("text", "")).strip().lower()
            lbl = str(ce.get("label", "")).strip().upper()
            if text and lbl:
                memory["entity_overrides"][text] = lbl

        for cq in correction.get("corrected_qa") or []:
            q_text = str(cq.get("question", "")).strip().lower()
            ans = str(cq.get("answer", "")).strip()
            if q_text and ans:
                memory["qa_overrides"].setdefault(q_text, []).append({
                    "answer": ans,
                    "answer_norm": ans.lower(),
                    "filename": item["filename"],
                })

        doc_label = correction.get("corrected_label")
        if doc_label:
            path = _resolve_cached_path(item["filename"])
            if path is not None:
                try:
                    emb_res = extract_embeddings(str(path), max_pages=1, include_vector=True)
                    pages = emb_res.get("pages", [])
                    if pages and pages[0].get("embedding"):
                        doc_embeddings.append(torch.tensor(pages[0]["embedding"], dtype=torch.float32))
                        doc_labels.append(str(doc_label).strip())
                except Exception:
                    pass

        used_ids.append(item["id"])

    LAYOUTLM_MEMORY_PATH.write_text(json.dumps(memory, indent=2), encoding="utf-8")

    adapter_metrics: dict[str, Any] = {
        "entity_rules": len(memory["entity_overrides"]),
        "qa_rules": len(memory["qa_overrides"]),
        "document_classes": [],
    }
    if doc_embeddings:
        emb_tensor = torch.stack(doc_embeddings)
        state = _train_linear_and_prototypes(emb_tensor, doc_labels)
        torch.save(state, LAYOUTLM_ADAPTER_PATH)
        adapter_metrics["document_classes"] = state["classes"]
        adapter_metrics["doc_train_accuracy"] = state["train_accuracy"]

    mark_items_trained(used_ids)
    clear_learner_caches()

    run = record_training_run(
        model_type="layoutlm",
        samples_used=len(used_ids),
        classes=adapter_metrics["document_classes"] or ["entities_and_qa"],
        metrics=adapter_metrics,
        artifact_path=str(LAYOUTLM_MEMORY_PATH).replace("\\", "/"),
    )
    return {"trained": True, **run}


def train_model(model_type: str = "all") -> dict[str, Any]:
    """Train one or all Active Learning adapters from human-verified feedback."""
    normalized = model_type.strip().lower()
    results: dict[str, Any] = {}

    if normalized in {"all", "clip", "sam_clip"}:
        results["clip"] = train_clip_from_feedback()
    if normalized in {"all", "sam", "sam_clip"}:
        results["sam"] = train_sam_from_feedback()
    if normalized in {"all", "layoutlm", "layoutlm_entities", "layoutlm_qa"}:
        results["layoutlm"] = train_layoutlm_from_feedback()

    if not results:
        raise ValueError(f"Unsupported model_type '{model_type}'")
    return results

from functools import lru_cache
from typing import Optional

import numpy as np
from PIL import Image
import torch
from torchvision.ops import nms
from transformers import SamModel, SamProcessor

from backend.models.clip_model import predict_batch

SAM_MODEL_ID = "facebook/sam-vit-base"


def get_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


@lru_cache(maxsize=1)
def _load_sam():
    device = get_device()
    processor = SamProcessor.from_pretrained(SAM_MODEL_ID)
    model = SamModel.from_pretrained(SAM_MODEL_ID).to(device)
    model.eval()
    return model, processor, device


def _mask_to_bbox(mask: np.ndarray) -> Optional[list[int]]:
    ys, xs = np.where(mask > 0)
    if len(xs) == 0 or len(ys) == 0:
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]


def _compute_stability_score(
    logits: torch.Tensor,
    mask_threshold: float = 0.0,
    offset: float = 1.0,
) -> torch.Tensor:
    intersections = (logits > (mask_threshold + offset)).sum(dim=(-2, -1)).float()
    unions = (logits > (mask_threshold - offset)).sum(dim=(-2, -1)).float()
    return torch.where(unions > 0, intersections / unions, torch.zeros_like(unions))


def _build_region_entry(
    region_id: int,
    mask: np.ndarray,
    iou_score: float,
    image_width: int,
    image_height: int,
    mask_confidence: Optional[float] = None,
    stability_score: Optional[float] = None,
) -> Optional[dict]:
    bbox = _mask_to_bbox(mask)
    if bbox is None:
        return None

    area = int(mask.sum())
    total_pixels = max(1, image_width * image_height)
    entry = {
        "region_id": region_id,
        "bbox": bbox,
        "area_pixels": area,
        "area_ratio": round(area / total_pixels, 4),
        "iou_score": round(float(iou_score), 4),
    }
    if mask_confidence is not None:
        entry["mask_confidence"] = round(float(mask_confidence), 4)
    if stability_score is not None:
        entry["stability_score"] = round(float(stability_score), 4)
    return entry


def _build_grid_points(width: int, height: int, points_per_side: int) -> list[list[float]]:
    n = max(2, points_per_side)
    step_x = width / n
    step_y = height / n
    xs = [step_x * (i + 0.5) for i in range(n)]
    ys = [step_y * (j + 0.5) for j in range(n)]
    return [[x, y] for y in ys for x in xs]


def segment_auto(
    image_path: str,
    pred_iou_thresh: float = 0.85,
    stability_score_thresh: float = 0.90,
    points_per_crop: int = 16,
    points_per_batch: int = 64,
    crops_nms_thresh: float = 0.7,
    max_regions: int = 25,
    return_masks: bool = False,
) -> dict:
    """Automatically segment salient objects/regions using a grid of SAM point prompts."""
    image = Image.open(image_path).convert("RGB")
    width, height = image.size
    model, processor, device = _load_sam()

    # Preprocess image and full point grid once, then extract vision embeddings once
    grid_points = _build_grid_points(width, height, points_per_crop)
    nested_pts = [[pt] for pt in grid_points]
    nested_labels = [[1] for _ in grid_points]

    img_inputs = processor(
        images=image,
        input_points=[nested_pts],
        input_labels=[nested_labels],
        return_tensors="pt",
    )
    pixel_values = img_inputs["pixel_values"].to(device)
    all_input_points = img_inputs["input_points"].to(device)
    all_input_labels = img_inputs["input_labels"].to(device)
    original_sizes = img_inputs["original_sizes"]
    reshaped_input_sizes = img_inputs["reshaped_input_sizes"]

    with torch.no_grad():
        image_embeddings = model.get_image_embeddings(pixel_values)

    candidate_logits: list[torch.Tensor] = []
    candidate_ious: list[float] = []
    candidate_stabilities: list[float] = []
    candidate_boxes: list[list[float]] = []

    orig_h, orig_w = int(original_sizes[0][0]), int(original_sizes[0][1])
    res_h, res_w = int(reshaped_input_sizes[0][0]), int(reshaped_input_sizes[0][1])

    batch_step = max(1, points_per_batch)
    for start in range(0, len(grid_points), batch_step):
        input_points = all_input_points[:, start : start + batch_step]
        input_labels = all_input_labels[:, start : start + batch_step]

        with torch.no_grad():
            outputs = model(
                image_embeddings=image_embeddings,
                input_points=input_points,
                input_labels=input_labels,
                multimask_output=True,
            )

        # pred_masks: (1, B, 3, 256, 256), iou_scores: (1, B, 3)
        raw_masks = outputs.pred_masks[0].detach().cpu()
        raw_ious = outputs.iou_scores[0].detach().cpu()

        flat_masks = raw_masks.reshape(-1, raw_masks.shape[-2], raw_masks.shape[-1])
        flat_ious = raw_ious.reshape(-1)
        flat_stability = _compute_stability_score(flat_masks)

        keep = (flat_ious >= pred_iou_thresh) & (flat_stability >= stability_score_thresh)
        if not keep.any():
            continue

        kept_masks = flat_masks[keep]
        kept_ious = flat_ious[keep]
        kept_stabilities = flat_stability[keep]

        # Compute approximate bounding boxes in original image coordinates for fast NMS
        # SAM low-res masks (256x256) correspond to padded 1024x1024 space -> valid area is (res_h/1024)*256
        mask_h, mask_w = kept_masks.shape[-2], kept_masks.shape[-1]
        valid_h = max(1, int(round(mask_h * (res_h / 1024.0))))
        valid_w = max(1, int(round(mask_w * (res_w / 1024.0))))

        for m_logits, iou_val, stab_val in zip(kept_masks, kept_ious, kept_stabilities):
            cropped_logits = m_logits[:valid_h, :valid_w]
            ys, xs = torch.where(cropped_logits > 0.0)
            if len(xs) == 0 or len(ys) == 0:
                continue
            x1 = float(xs.min().item()) * (orig_w / valid_w)
            y1 = float(ys.min().item()) * (orig_h / valid_h)
            x2 = float(xs.max().item() + 1) * (orig_w / valid_w)
            y2 = float(ys.max().item() + 1) * (orig_h / valid_h)
            if x2 <= x1 or y2 <= y1:
                continue

            candidate_logits.append(m_logits)
            candidate_ious.append(float(iou_val.item()))
            candidate_stabilities.append(float(stab_val.item()))
            candidate_boxes.append([x1, y1, x2, y2])

    if not candidate_logits:
        result = {
            "model": SAM_MODEL_ID,
            "mode": "auto",
            "image_size": {"width": width, "height": height},
            "total_regions": 0,
            "regions": [],
        }
        if return_masks:
            result["_masks"] = []
        return result

    boxes_tensor = torch.tensor(candidate_boxes, dtype=torch.float32)
    scores_tensor = torch.tensor(candidate_ious, dtype=torch.float32)
    keep_indices = nms(boxes_tensor, scores_tensor, crops_nms_thresh)[:max_regions]

    selected_lowres = (
        torch.stack([candidate_logits[i] for i in keep_indices])
        .unsqueeze(0)
        .unsqueeze(0)
    )
    upscaled = processor.image_processor.post_process_masks(
        selected_lowres,
        original_sizes.cpu(),
        reshaped_input_sizes.cpu(),
        binarize=False,
    )[0][0]

    regions = []
    selected_masks = []
    for region_idx, orig_idx in enumerate(keep_indices.tolist()):
        logits_hw = upscaled[region_idx]
        probs_hw = torch.sigmoid(logits_hw)
        binary_mask = (logits_hw > 0.0).numpy()
        mask_conf = (
            float(probs_hw[binary_mask].mean().item())
            if binary_mask.any()
            else float(probs_hw.max().item())
        )
        entry = _build_region_entry(
            region_id=region_idx,
            mask=binary_mask,
            iou_score=candidate_ious[orig_idx],
            image_width=width,
            image_height=height,
            mask_confidence=mask_conf,
            stability_score=candidate_stabilities[orig_idx],
        )
        if entry is not None:
            regions.append(entry)
            selected_masks.append(binary_mask)

    result = {
        "model": SAM_MODEL_ID,
        "mode": "auto",
        "image_size": {"width": width, "height": height},
        "total_regions": len(regions),
        "regions": regions,
    }
    if regions:
        from backend.active_learning.learner import SAM_CALIBRATOR_PATH, calibrate_sam_regions

        if SAM_CALIBRATOR_PATH.is_file():
            calibrate_sam_regions(regions)
    if return_masks:
        result["_masks"] = selected_masks
    return result


def segment_with_prompts(
    image_path: str,
    points: Optional[list[list[float]]] = None,
    point_labels: Optional[list[int]] = None,
    boxes: Optional[list[list[float]]] = None,
    multimask_output: bool = True,
    return_masks: bool = False,
) -> dict:
    """Segment specific regions using point and/or bounding-box prompts."""
    if not points and not boxes:
        raise ValueError("Provide at least one point or bounding box prompt")

    image = Image.open(image_path).convert("RGB")
    width, height = image.size
    model, processor, device = _load_sam()

    processor_kwargs: dict = {"images": image, "return_tensors": "pt"}
    if points is not None:
        for pt in points:
            if len(pt) != 2:
                raise ValueError("Each point must have [x, y] coordinates")
        if point_labels is not None and len(point_labels) != len(points):
            raise ValueError("point_labels length must match points length")
        labels = point_labels if point_labels is not None else [1] * len(points)
        processor_kwargs["input_points"] = [[points]]
        processor_kwargs["input_labels"] = [[labels]]

    if boxes is not None:
        for box in boxes:
            if len(box) != 4:
                raise ValueError("Each box must have [x1, y1, x2, y2] coordinates")
        processor_kwargs["input_boxes"] = [boxes]

    inputs = processor(**processor_kwargs).to(device)

    with torch.no_grad():
        outputs = model(**inputs, multimask_output=multimask_output)

    post_masks = processor.image_processor.post_process_masks(
        outputs.pred_masks.cpu(),
        inputs["original_sizes"].cpu(),
        inputs["reshaped_input_sizes"].cpu(),
        binarize=False,
    )

    logits_tensor = post_masks[0]
    iou_tensor = outputs.iou_scores[0].cpu()

    regions = []
    selected_masks = []
    region_idx = 0

    for prompt_idx in range(logits_tensor.shape[0]):
        prompt_logits = logits_tensor[prompt_idx]
        prompt_ious = iou_tensor[prompt_idx]
        best_idx = int(prompt_ious.argmax().item())

        best_logits = prompt_logits[best_idx]
        probs = torch.sigmoid(best_logits)
        binary_mask = (best_logits > 0.0).numpy()

        mask_conf = (
            float(probs[binary_mask].mean().item())
            if binary_mask.any()
            else float(probs.max().item())
        )
        entry = _build_region_entry(
            region_id=region_idx,
            mask=binary_mask,
            iou_score=float(prompt_ious[best_idx].item()),
            image_width=width,
            image_height=height,
            mask_confidence=mask_conf,
        )
        if entry is not None:
            entry["prompt_index"] = prompt_idx
            regions.append(entry)
            selected_masks.append(binary_mask)
            region_idx += 1

    result = {
        "model": SAM_MODEL_ID,
        "mode": "prompted",
        "image_size": {"width": width, "height": height},
        "total_regions": len(regions),
        "regions": regions,
    }
    if regions:
        from backend.active_learning.learner import SAM_CALIBRATOR_PATH, calibrate_sam_regions

        if SAM_CALIBRATOR_PATH.is_file():
            calibrate_sam_regions(regions)
    if return_masks:
        result["_masks"] = selected_masks
    return result


def _crop_region(
    image: Image.Image,
    bbox: list[int],
    pad_px: int = 4,
) -> Image.Image:
    width, height = image.size
    x1 = max(0, bbox[0] - pad_px)
    y1 = max(0, bbox[1] - pad_px)
    x2 = min(width, bbox[2] + pad_px + 1)
    y2 = min(height, bbox[3] + pad_px + 1)
    return image.crop((x1, y1, x2, y2))


def segment_and_label(
    image_path: str,
    labels: list[str],
    points: Optional[list[list[float]]] = None,
    point_labels: Optional[list[int]] = None,
    boxes: Optional[list[list[float]]] = None,
    pred_iou_thresh: float = 0.85,
    stability_score_thresh: float = 0.90,
    points_per_crop: int = 16,
    max_regions: int = 20,
    top_k_labels: int = 3,
) -> dict:
    """Segment image regions with SAM and classify each region zero-shot with CLIP."""
    if not labels:
        raise ValueError("Labels are required for zero-shot region labeling")

    if points or boxes:
        seg_result = segment_with_prompts(
            image_path=image_path,
            points=points,
            point_labels=point_labels,
            boxes=boxes,
        )
    else:
        seg_result = segment_auto(
            image_path=image_path,
            pred_iou_thresh=pred_iou_thresh,
            stability_score_thresh=stability_score_thresh,
            points_per_crop=points_per_crop,
            max_regions=max_regions,
        )

    regions = seg_result["regions"]
    if not regions:
        return seg_result

    image = Image.open(image_path).convert("RGB")
    crops = [_crop_region(image, region["bbox"]) for region in regions]

    probs_tensor = predict_batch(crops, labels)

    for region, prob_row in zip(regions, probs_tensor):
        scored = [
            {"label": label, "score": round(float(prob.item()), 4)}
            for label, prob in zip(labels, prob_row)
        ]
        scored.sort(key=lambda item: item["score"], reverse=True)
        region["top_label"] = scored[0]["label"]
        region["top_score"] = scored[0]["score"]
        region["predictions"] = scored[:top_k_labels]

    return seg_result

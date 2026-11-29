from functools import lru_cache
from typing import Optional

import torch
import torch.nn.functional as F
from transformers import (
    LayoutLMv3ForTokenClassification,
    LayoutLMv3Model,
    LayoutLMv3Processor,
    pipeline,
)

from backend.models.document_extractor import ExtractedPage, extract_document_pages

LAYOUTLM_BASE_ID = "microsoft/layoutlmv3-base"
LAYOUTLM_NER_ID = "nielsr/layoutlmv3-finetuned-funsd"
LAYOUTLM_QA_ID = "impira/layoutlm-document-qa"

DEFAULT_NER_LABELS = {
    0: "O",
    1: "B-HEADER",
    2: "I-HEADER",
    3: "B-QUESTION",
    4: "I-QUESTION",
    5: "B-ANSWER",
    6: "I-ANSWER",
}


def get_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def _load_layoutlmv3_processor(model_id: str) -> LayoutLMv3Processor:
    processor = LayoutLMv3Processor.from_pretrained(model_id, apply_ocr=False)
    processor.image_processor.apply_ocr = False
    return processor


@lru_cache(maxsize=1)
def _load_embedder():
    device = get_device()
    processor = _load_layoutlmv3_processor(LAYOUTLM_BASE_ID)
    model = LayoutLMv3Model.from_pretrained(LAYOUTLM_BASE_ID).to(device)
    model.eval()
    return model, processor, device


@lru_cache(maxsize=1)
def _load_ner_model():
    device = get_device()
    processor = _load_layoutlmv3_processor(LAYOUTLM_NER_ID)
    model = LayoutLMv3ForTokenClassification.from_pretrained(LAYOUTLM_NER_ID).to(device)
    model.eval()
    return model, processor, device


@lru_cache(maxsize=1)
def _load_qa_pipeline():
    device_index = 0 if get_device() == "cuda" else -1
    return pipeline(
        "document-question-answering",
        model=LAYOUTLM_QA_ID,
        device=device_index,
    )


def _encode_page(processor: LayoutLMv3Processor, page: ExtractedPage, max_length: int = 512):
    return processor(
        images=page.image,
        text=page.words,
        boxes=page.boxes,
        padding="max_length",
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )


def _extract_page_embedding(
    page: ExtractedPage,
    include_vector: bool = False,
) -> dict:
    model, processor, device = _load_embedder()
    encoding = _encode_page(processor, page)
    inputs = {k: v.to(device) for k, v in encoding.items()}

    with torch.no_grad():
        outputs = model(**inputs)

    # Mean-pool text + visual sequence tokens (excluding padding if text exists)
    hidden = outputs.last_hidden_state[0]
    pooled = F.normalize(hidden.mean(dim=0), p=2, dim=-1).cpu()

    result = {
        "page": page.page_number,
        "text_source": page.text_source,
        "word_count": len(page.words),
        "embedding_dim": int(pooled.shape[0]),
        "norm": round(float(pooled.norm().item()), 4),
    }
    if include_vector:
        result["embedding"] = [round(float(x), 6) for x in pooled.tolist()]
    return result


def _merge_boxes(boxes: list[list[int]]) -> list[int]:
    return [
        min(b[0] for b in boxes),
        min(b[1] for b in boxes),
        max(b[2] for b in boxes),
        max(b[3] for b in boxes),
    ]


def _predict_page_entities(page: ExtractedPage) -> dict:
    if not page.words:
        return {
            "page": page.page_number,
            "text_source": page.text_source,
            "word_count": 0,
            "entities": [],
            "mean_confidence": 0.0,
        }

    model, processor, device = _load_ner_model()
    encoding = _encode_page(processor, page)
    word_ids = encoding.word_ids(batch_index=0)
    inputs = {k: v.to(device) for k, v in encoding.items()}

    with torch.no_grad():
        logits = model(**inputs).logits[0]

    probs = torch.softmax(logits, dim=-1).cpu()
    id2label = getattr(model.config, "id2label", None) or DEFAULT_NER_LABELS

    # Pick the first subword token per word_id to preserve word-level alignment
    word_predictions: list[tuple[int, str, float]] = []
    seen_words: set[int] = set()
    for token_idx, word_idx in enumerate(word_ids):
        if word_idx is None or word_idx in seen_words or word_idx >= len(page.words):
            continue
        seen_words.add(word_idx)
        token_probs = probs[token_idx]
        label_idx = int(token_probs.argmax().item())
        label_name = id2label.get(label_idx, id2label.get(str(label_idx), "O"))
        conf = float(token_probs[label_idx].item())
        word_predictions.append((word_idx, label_name, conf))

    entities = []
    current_words: list[str] = []
    current_boxes: list[list[int]] = []
    current_scores: list[float] = []
    current_type: Optional[str] = None

    def flush_entity():
        nonlocal current_words, current_boxes, current_scores, current_type
        if current_type and current_words:
            entities.append({
                "text": " ".join(current_words),
                "label": current_type,
                "score": round(sum(current_scores) / len(current_scores), 4),
                "bbox": _merge_boxes(current_boxes),
            })
        current_words = []
        current_boxes = []
        current_scores = []
        current_type = None

    for word_idx, raw_label, conf in word_predictions:
        if raw_label == "O":
            flush_entity()
            continue

        prefix, _, entity_type = raw_label.partition("-")
        entity_type = entity_type or raw_label

        if prefix == "B" or (current_type is not None and entity_type != current_type):
            flush_entity()
            current_type = entity_type

        if current_type is None:
            current_type = entity_type

        current_words.append(page.words[word_idx])
        current_boxes.append(page.boxes[word_idx])
        current_scores.append(conf)

    flush_entity()

    all_scores = [score for _, _, score in word_predictions]
    mean_conf = round(sum(all_scores) / len(all_scores), 4) if all_scores else 0.0

    return {
        "page": page.page_number,
        "text_source": page.text_source,
        "word_count": len(page.words),
        "entity_count": len(entities),
        "mean_confidence": mean_conf,
        "entities": entities,
    }


def _answer_page_questions(
    pages: list[ExtractedPage],
    questions: list[str],
    top_k: int = 1,
) -> list[dict]:
    qa_pipe = _load_qa_pipeline()
    qa_results = []

    for question in questions:
        candidates = []
        for page in pages:
            if not page.words:
                continue
            word_boxes = list(zip(page.words, page.boxes))
            outputs = qa_pipe(
                image=page.image,
                question=question,
                word_boxes=word_boxes,
                top_k=top_k,
            )
            if isinstance(outputs, dict):
                outputs = [outputs]

            for item in outputs:
                start_idx = item.get("start")
                end_idx = item.get("end")
                bbox = None
                if (
                    isinstance(start_idx, int)
                    and isinstance(end_idx, int)
                    and 0 <= start_idx <= end_idx < len(page.boxes)
                ):
                    bbox = _merge_boxes(page.boxes[start_idx : end_idx + 1])

                candidates.append({
                    "page": page.page_number,
                    "answer": item.get("answer"),
                    "score": round(float(item.get("score", 0.0)), 4),
                    "bbox": bbox,
                })

        candidates.sort(key=lambda item: item["score"], reverse=True)
        best = candidates[0] if candidates else None
        qa_results.append({
            "question": question,
            "best_answer": best,
            "candidates": candidates[:top_k],
        })

    return qa_results


def extract_embeddings(
    file_path: str,
    max_pages: int = 5,
    include_vector: bool = False,
) -> dict:
    pages = extract_document_pages(file_path, max_pages=max_pages)
    return {
        "model": LAYOUTLM_BASE_ID,
        "total_pages": len(pages),
        "pages": [
            _extract_page_embedding(page, include_vector=include_vector)
            for page in pages
        ],
    }


def predict_entities(file_path: str, max_pages: int = 5) -> dict:
    from backend.active_learning.learner import LAYOUTLM_MEMORY_PATH, apply_layoutlm_feedback

    pages = extract_document_pages(file_path, max_pages=max_pages)
    result = {
        "model": LAYOUTLM_NER_ID,
        "total_pages": len(pages),
        "pages": [_predict_page_entities(page) for page in pages],
    }
    if LAYOUTLM_MEMORY_PATH.is_file():
        apply_layoutlm_feedback(result)
    return result


def answer_questions(
    file_path: str,
    questions: list[str],
    max_pages: int = 5,
    top_k: int = 1,
) -> dict:
    from backend.active_learning.learner import LAYOUTLM_MEMORY_PATH, apply_layoutlm_feedback

    if not questions:
        raise ValueError("At least one question is required for Document QA")
    pages = extract_document_pages(file_path, max_pages=max_pages)
    result = {
        "model": LAYOUTLM_QA_ID,
        "total_pages": len(pages),
        "qa_results": _answer_page_questions(pages, questions, top_k=top_k),
    }
    if LAYOUTLM_MEMORY_PATH.is_file():
        apply_layoutlm_feedback(result)
    return result


def analyze_document(
    file_path: str,
    tasks: Optional[list[str]] = None,
    questions: Optional[list[str]] = None,
    max_pages: int = 5,
    top_k: int = 1,
    include_embedding_vector: bool = False,
) -> dict:
    """Run hybrid LayoutLM analysis (entities, zero-shot QA, embeddings) on a PDF or image."""
    requested = set(tasks or ["entities", "embeddings"])
    if questions:
        requested.add("qa")

    pages = extract_document_pages(file_path, max_pages=max_pages)
    response: dict = {
        "total_pages": len(pages),
        "pages_summary": [
            {
                "page": p.page_number,
                "width": p.width,
                "height": p.height,
                "word_count": len(p.words),
                "text_source": p.text_source,
            }
            for p in pages
        ],
    }

    if "entities" in requested:
        response["entities"] = {
            "model": LAYOUTLM_NER_ID,
            "pages": [_predict_page_entities(page) for page in pages],
        }

    if "qa" in requested:
        if not questions:
            raise ValueError("questions must be provided when 'qa' task is requested")
        response["qa"] = {
            "model": LAYOUTLM_QA_ID,
            "results": _answer_page_questions(pages, questions, top_k=top_k),
        }

    if "embeddings" in requested:
        response["embeddings"] = {
            "model": LAYOUTLM_BASE_ID,
            "pages": [
                _extract_page_embedding(page, include_vector=include_embedding_vector)
                for page in pages
            ],
        }

    from backend.active_learning.learner import LAYOUTLM_MEMORY_PATH, apply_layoutlm_feedback

    if LAYOUTLM_MEMORY_PATH.is_file():
        apply_layoutlm_feedback(response)

    return response

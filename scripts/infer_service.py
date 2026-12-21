"""Standalone single-image inference service with uncalibrated sequence-logprob confidence.

Designed for direct integration by Task 5 (Web App / Gradio / FastAPI):
- Works via `from scripts.infer_service import PantryLensPredictor` (from repo root)
  and CLI `python scripts/05_infer_service.py ...`.
- Lightweight `mock=True` mode requires only Pillow (no torch / transformers / scikit-learn).
- Supports file path (`str`/`Path`), `PIL.Image`, `numpy.ndarray` (Gradio default),
  and `bytes` / binary file-like objects (FastAPI `UploadFile`).
- Keeps the exact locked prompt used during zero-shot and LoRA fine-tuning, and applies
  EXIF orientation correction on all image inputs.
- Computes raw (uncalibrated) sequence probability confidence from token transition logprobs.
  Note: 2-epoch fine-tuned 4B models can remain overconfident on OOD edge cases, so
  `needs_human_review` is an auxiliary hint and the UI should always display `notice`.
- Thread-safe for concurrent web requests, supports CUDA (BF16/FP16) / Apple MPS / CPU fallback.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import threading
from pathlib import Path
from time import perf_counter
from typing import Any

from PIL import Image, ImageOps

try:
    from scripts.common import (
        IMAGE_PATCH_SIZE,
        LABELS,
        MAX_NEW_TOKENS,
        MAX_PIXELS,
        MIN_PIXELS,
        PROMPT,
        open_rgb_image,
        parse_label,
    )
except ModuleNotFoundError as exc:
    if exc.name not in ("scripts", "scripts.common"):
        raise
    from common import (
        IMAGE_PATCH_SIZE,
        LABELS,
        MAX_NEW_TOKENS,
        MAX_PIXELS,
        MIN_PIXELS,
        PROMPT,
        open_rgb_image,
        parse_label,
    )

SAFETY_NOTICE = "仅基于图像可见外观判断，不作为食品安全、是否可食用或剩余保质期依据。"


def _coerce_rgb_pil(image: Any) -> Image.Image:
    """Normalize Path/str, PIL.Image, bytes/BytesIO, or numpy.ndarray into EXIF-corrected RGB PIL.Image."""
    if isinstance(image, Image.Image):
        return ImageOps.exif_transpose(image).convert("RGB")
    if isinstance(image, (str, Path)):
        return open_rgb_image(image)
    if isinstance(image, (bytes, bytearray, memoryview)):
        with Image.open(io.BytesIO(image)) as im:
            return ImageOps.exif_transpose(im).convert("RGB")
    if hasattr(image, "read"):
        data = image.read()
        with Image.open(io.BytesIO(data)) as im:
            return ImageOps.exif_transpose(im).convert("RGB")
    # Duck-type numpy.ndarray (e.g., Gradio gr.Image default output) without hard numpy import
    if hasattr(image, "shape") and hasattr(image, "dtype"):
        return Image.fromarray(image).convert("RGB")
    raise TypeError(
        f"Unsupported image type {type(image).__name__}; expected str/Path, PIL.Image, bytes, file-like, or ndarray"
    )


def _resolve_device_and_dtype(torch_mod, device: str, dtype: str):
    if device == "auto":
        if torch_mod.cuda.is_available():
            resolved_device = "cuda:0"
        elif hasattr(torch_mod.backends, "mps") and torch_mod.backends.mps.is_available():
            resolved_device = "mps"
        else:
            resolved_device = "cpu"
    else:
        resolved_device = device

    if dtype == "auto":
        if resolved_device.startswith("cuda") and torch_mod.cuda.is_available():
            resolved_dtype = (
                torch_mod.bfloat16 if torch_mod.cuda.is_bf16_supported() else torch_mod.float16
            )
        elif resolved_device == "mps":
            resolved_dtype = torch_mod.float16
        else:
            resolved_dtype = torch_mod.float32
    else:
        dtype_map = {
            "bfloat16": torch_mod.bfloat16,
            "bf16": torch_mod.bfloat16,
            "float16": torch_mod.float16,
            "fp16": torch_mod.float16,
            "float32": torch_mod.float32,
            "fp32": torch_mod.float32,
        }
        if dtype.lower() not in dtype_map:
            raise ValueError(f"Unsupported dtype {dtype!r}; choose from auto/bf16/fp16/fp32")
        resolved_dtype = dtype_map[dtype.lower()]

    return resolved_device, resolved_dtype


class PantryLensPredictor:
    def __init__(
        self,
        base_model_path: str | Path | None = None,
        adapter_path: str | Path | None = None,
        merge_adapter: bool = True,
        review_threshold: float = 0.85,
        device: str = "auto",
        dtype: str = "auto",
        mock: bool = False,
    ) -> None:
        self.review_threshold = review_threshold
        self.mock = mock
        self._lock = threading.Lock()
        self.model = None
        self.processor = None
        self._torch = None
        self._process_vision_info = None
        self._eos_ids: set[int] = set()
        self._prompt_text: str = ""

        if mock:
            return
        if base_model_path is None:
            raise ValueError("base_model_path is required when mock=False")

        import torch
        from peft import PeftModel
        from qwen_vl_utils import process_vision_info
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        self._torch = torch
        self._process_vision_info = process_vision_info

        resolved_device, resolved_dtype = _resolve_device_and_dtype(torch, device, dtype)
        device_map = {"": resolved_device} if resolved_device.startswith("cuda") else None

        self.processor = AutoProcessor.from_pretrained(str(base_model_path))
        self.processor.tokenizer.padding_side = "left"

        base = Qwen3VLForConditionalGeneration.from_pretrained(
            str(base_model_path),
            dtype=resolved_dtype,
            device_map=device_map,
            attn_implementation="sdpa",
        )
        if not resolved_device.startswith("cuda"):
            base = base.to(resolved_device)

        if adapter_path is not None:
            model = PeftModel.from_pretrained(base, str(adapter_path))
            if merge_adapter:
                model = model.merge_and_unload()
        else:
            model = base
        self.model = model.eval()

        dummy_conv = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": "placeholder"},
                    {"type": "text", "text": PROMPT},
                ],
            }
        ]
        self._prompt_text = self.processor.apply_chat_template(
            dummy_conv, tokenize=False, add_generation_prompt=True
        )
        for tid in (self.processor.tokenizer.eos_token_id, self.processor.tokenizer.pad_token_id):
            if tid is not None:
                self._eos_ids.add(int(tid))
        gen_eos = getattr(self.model.generation_config, "eos_token_id", None)
        if isinstance(gen_eos, list):
            self._eos_ids.update(int(x) for x in gen_eos)
        elif gen_eos is not None:
            self._eos_ids.add(int(gen_eos))

    def _predict_mock(self, pil_img: Image.Image, t0: float) -> dict[str, Any]:
        digest = hashlib.sha256(pil_img.resize((32, 32)).tobytes()).digest()
        label = LABELS[digest[0] % len(LABELS)]
        conf = round(0.75 + (digest[1] / 255.0) * 0.24, 4)
        fruit, state = label.split("_")
        elapsed_ms = (perf_counter() - t0) * 1000.0
        return {
            "fruit": fruit,
            "state": state,
            "label": label,
            "confidence": conf,
            "raw_output": label,
            "is_valid": True,
            "is_strict_match": True,
            "needs_human_review": conf < self.review_threshold,
            "notice": SAFETY_NOTICE,
            "latency_ms": round(elapsed_ms, 2),
            "mock": True,
        }

    def predict(self, image: Any) -> dict[str, Any]:
        t0 = perf_counter()
        pil_img = _coerce_rgb_pil(image)

        if self.mock:
            return self._predict_mock(pil_img, t0)

        torch = self._torch
        conv = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "image": pil_img,
                        "min_pixels": MIN_PIXELS,
                        "max_pixels": MAX_PIXELS,
                    },
                    {"type": "text", "text": PROMPT},
                ],
            }
        ]
        resized, _ = self._process_vision_info([conv], image_patch_size=IMAGE_PATCH_SIZE)

        with self._lock:
            inputs = self.processor(
                text=[self._prompt_text],
                images=resized,
                do_resize=False,
                padding=True,
                return_tensors="pt",
            ).to(self.model.device)
            prompt_len = inputs["input_ids"].shape[1]
            with torch.inference_mode():
                out = self.model.generate(
                    **inputs,
                    do_sample=False,
                    max_new_tokens=MAX_NEW_TOKENS,
                    return_dict_in_generate=True,
                    output_scores=True,
                )
                sequences, logits = out.sequences, out.scores
                # Keep log-softmax precise for near-certain labels on Apple Silicon.
                if self.model.device.type == "mps":
                    sequences = sequences.cpu()
                    logits = tuple(step.cpu().float() for step in logits)
                transition_scores = self.model.compute_transition_scores(
                    sequences, logits, normalize_logits=True
                )
            if self.model.device.type == "cuda":
                torch.cuda.synchronize(self.model.device)
            gen_ids = out.sequences[0, prompt_len:]
            scores = transition_scores[0]
            raw = self.processor.decode(
                gen_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )

        elapsed_ms = (perf_counter() - t0) * 1000.0
        logprob_sum = 0.0
        n_tok = 0
        for tok_id, lp in zip(gen_ids.tolist(), scores.tolist()):
            if tok_id in self._eos_ids:
                break
            if math.isfinite(lp):
                logprob_sum += lp
                n_tok += 1
        raw_conf = math.exp(logprob_sum) if n_tok > 0 else 0.0
        conf = round(max(0.0, min(1.0, raw_conf)), 4)

        label, strict = parse_label(raw)
        fruit, state = label.split("_") if label else (None, None)

        return {
            "fruit": fruit,
            "state": state,
            "label": label,
            "confidence": conf,
            "raw_output": raw,
            "is_valid": label is not None,
            "is_strict_match": strict,
            "needs_human_review": (label is None) or (conf < self.review_threshold),
            "notice": SAFETY_NOTICE,
            "latency_ms": round(elapsed_ms, 2),
            "mock": False,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", type=Path, default=None)
    parser.add_argument("--adapter", type=Path, default=None)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--no-merge", action="store_true")
    parser.add_argument("--device", default="auto", help="auto / cuda:0 / mps / cpu")
    parser.add_argument("--dtype", default="auto", help="auto / bf16 / fp16 / fp32")
    parser.add_argument("--review-threshold", type=float, default=0.85)
    parser.add_argument("--mock", action="store_true", help="CPU-only deterministic mock for frontend integration")
    args = parser.parse_args()

    predictor = PantryLensPredictor(
        base_model_path=args.base_model,
        adapter_path=args.adapter,
        merge_adapter=not args.no_merge,
        review_threshold=args.review_threshold,
        device=args.device,
        dtype=args.dtype,
        mock=args.mock,
    )
    res = predictor.predict(args.image)
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

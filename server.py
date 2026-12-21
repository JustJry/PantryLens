"""PantryLens single-process web service. Start with python server.py."""
from __future__ import annotations

import io
import os
import threading
from contextlib import asynccontextmanager
from pathlib import Path

# Some operations used by the vision transformer are unavailable on older MPS versions.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps

from scripts.common import PROMPT
from scripts.infer_service import PantryLensPredictor, SAFETY_NOTICE

ROOT = Path(__file__).resolve().parent
STATIC = ROOT / "static"
BASE = Path(os.getenv("PANTRY_MODEL", ROOT / "models" / "Qwen3-VL-4B-Instruct"))
ADAPTER = ROOT / "adapters" / "qwen3_vl_4b_lora_best_ep2.0"
MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 24_000_000
# Avoid multiple concurrent large image decodes and GPU allocations.
slot = threading.BoundedSemaphore(1)


def load_predictor():
    if not (BASE / "config.json").is_file() or not list(BASE.glob("*.safetensors")):
        raise RuntimeError("未找到 4B 基座，请先运行 python download_model.py 或设置 PANTRY_MODEL。")
    if not (ADAPTER / "adapter_model.safetensors").is_file():
        raise RuntimeError(f"请检查 LoRA 权重目录 {ADAPTER}")
    print("正在加载 Qwen3-VL-4B-Instruct，合并 LoRA 权重…", flush=True)
    import torch
    device = os.getenv("PANTRY_DEVICE", "auto")
    use_mps = device == "mps" or (device == "auto" and torch.backends.mps.is_available())
    predictor = PantryLensPredictor(
        base_model_path=BASE, adapter_path=ADAPTER, merge_adapter=True,
        device=device, review_threshold=0.85,
        dtype="bf16" if use_mps and torch.backends.mps.is_macos_or_newer(14, 0) else "auto",
    )
    # PyTorch 2.8 SDPA on Apple MPS produced invalid generations on all six examples.
    if use_mps:
        predictor.model.set_attn_implementation("eager")
    return predictor


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.predictor = load_predictor()
    yield
    del app.state.predictor


app = FastAPI(title="PantryLens", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.middleware("http")
async def guard_request(request: Request, call_next):
    if request.method == "POST":
        size = request.headers.get("content-length", "")
        if not size.isdecimal():
            return JSONResponse({"detail": "请提供请求长度。"}, status_code=411)
        if int(size) > MAX_BYTES + 32768:
            return JSONResponse({"detail": "图片过大，请选择 10 MB 以内的图片。"}, status_code=413)
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    if request.url.path.startswith("/api/") or request.url.path == "/":
        response.headers["Cache-Control"] = "no-store"
    return response


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/config")
def config():
    return {"model": "Qwen3-VL-4B · LoRA", "prompt": PROMPT, "notice": SAFETY_NOTICE,
            "max_bytes": MAX_BYTES, "max_pixels": MAX_PIXELS}


def decode_image(data: bytes):
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "图片过大，请选择 10 MB 以内的图片。")
    try:
        with Image.open(io.BytesIO(data), formats=("JPEG", "PNG", "WEBP")) as im:
            w, h = im.size
            if w * h > MAX_PIXELS or max(w, h) > 200 * min(w, h):
                raise HTTPException(422, "图片分辨率过高或过于狭长，请裁剪后重试。")
            if getattr(im, "is_animated", False):
                raise HTTPException(422, "请选择静态图片。")
            return ImageOps.exif_transpose(im).convert("RGB")
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError) as exc:
        raise HTTPException(422, "无法读取图片，请选择完整的 JPG、PNG 或 WebP 图片。") from exc


@app.post("/api/predict")
def predict(image: UploadFile = File(...), prompt: str = Form(...)):
    # Browsers encode textarea-style multipart line breaks as CRLF.
    if prompt.replace("\r\n", "\n") != PROMPT:
        raise HTTPException(400, "检测指令与训练版本不一致，请刷新页面。")
    if not slot.acquire(blocking=False):
        raise HTTPException(429, "模型正在处理其他图片，请稍后重试。")
    try:
        picture = decode_image(image.file.read(MAX_BYTES + 1))
        return app.state.predictor.predict(picture)
    finally:
        slot.release()


if __name__ == "__main__":
    uvicorn.run(app, host=os.getenv("PANTRY_HOST", "127.0.0.1"),
                port=int(os.getenv("PANTRY_PORT", "7860")))

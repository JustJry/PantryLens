# Qwen3-VL-4B-Instruct LoRA Adapter (Primary Selected Model: Exp1 ep2.0)

- **Base Model**: `Qwen/Qwen3-VL-4B-Instruct`
- **LoRA Config**: `scope=llm` (frozen ViT & Merger), `r=16`, `lora_alpha=32`, `lora_dropout=0.05`
- **Training**: `lr=1e-4`, cosine decay + 5% warmup, effective `batch_size=32`, `2.0 epochs` (BF16, SDPA, assistant-only loss)
- **Validation Selection (n=1,347)**: Macro-F1 = `99.92%` (Accuracy `99.93%`, Fresh FPR `0.00%`)
- **Public Test (n=1,351)**: Macro-F1 = `100.00%`, Rotten Recall = `100.00%`, Fresh FPR = `0.00%`, Invalid = `0.00%`
- **Home Real-Photo Test (n=60)**: Macro-F1 = `98.33%` (59/60), Rotten Recall = `100.00%`, Fresh FPR = `3.33%`, Invalid = `0.00%`
- **Usage**: See root `README.md` and `scripts/infer_service.py`.

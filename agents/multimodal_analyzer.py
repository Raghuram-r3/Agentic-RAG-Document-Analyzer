"""
agents/multimodal_analyzer.py
------------------------------
Vision-language analysis of charts, tables, and images in documents
using Qwen2.5-VL-2B-Instruct.

Upgrade path: change MODEL_ID to "Qwen/Qwen2.5-VL-7B-Instruct" when
higher VRAM is available. See FUTURE_7B_MODEL_UPGRADE.md for details.
"""

from __future__ import annotations

import os
from io import BytesIO

# ── Model config ───────────────────────────────────────────────────────────────
MODEL_ID = os.getenv("QWEN_MODEL_ID", "Qwen/Qwen2.5-VL-2B-Instruct")
LOAD_IN_4BIT = os.getenv("QWEN_LOAD_IN_4BIT", "false").lower() == "true"
DEVICE = os.getenv("QWEN_DEVICE", "auto")

# ── Lazy singletons ────────────────────────────────────────────────────────────
_model = None
_processor = None
_model_loaded = False


def _load_model():
    """Load Qwen2.5-VL model and processor (called once on first use)."""
    global _model, _processor, _model_loaded

    if _model_loaded:
        return

    try:
        import torch
        from transformers import AutoModelForVision2Seq, AutoProcessor

        quant_kwargs = {}
        if LOAD_IN_4BIT:
            from transformers import BitsAndBytesConfig
            quant_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
            )

        _processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)
        _model = AutoModelForVision2Seq.from_pretrained(
            MODEL_ID,
            torch_dtype=torch.float16,
            device_map=DEVICE,
            trust_remote_code=True,
            low_cpu_mem_usage=True,
            **quant_kwargs,
        )
        _model.eval()
        _model_loaded = True
        print(f"[MultimodalAnalyzer] Loaded {MODEL_ID} on device: {DEVICE}")

    except Exception as e:
        print(f"[MultimodalAnalyzer] WARNING: Could not load model — {e}")
        print("[MultimodalAnalyzer] Falling back to text-only stub.")
        _model_loaded = True  # Mark as attempted; stub will be used


class MultimodalAnalyzer:
    """Analyzes images, charts, and tables from document pages.

    Uses Qwen2.5-VL-2B-Instruct. Falls back to a descriptive stub if
    the model cannot be loaded (e.g., insufficient memory).
    """

    def __init__(self) -> None:
        _load_model()

    def analyze_page_image(
        self,
        image_bytes: bytes,
        query: str = "Describe the content of this image in detail.",
    ) -> str:
        """Analyze an image and return a natural language description.

        Args:
            image_bytes: Raw image bytes (PNG or JPEG).
            query:       Instruction or question for the vision model.

        Returns:
            Natural language description of the image content.
        """
        if _model is None or _processor is None:
            return self._fallback_description(query)

        try:
            from PIL import Image
            import torch

            image = Image.open(BytesIO(image_bytes)).convert("RGB")

            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
                        {"type": "text", "text": query},
                    ],
                }
            ]

            text_input = _processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = _processor(
                text=[text_input],
                images=[image],
                return_tensors="pt",
            )
            # Move inputs to model device
            device = next(_model.parameters()).device
            inputs = {k: v.to(device) for k, v in inputs.items()}

            with torch.no_grad():
                output_ids = _model.generate(
                    **inputs,
                    max_new_tokens=512,
                    do_sample=False,
                )

            # Decode only the newly generated tokens
            input_len = inputs["input_ids"].shape[1]
            generated = output_ids[0][input_len:]
            return _processor.decode(generated, skip_special_tokens=True).strip()

        except Exception as e:
            return f"[Image analysis error: {e}]"

    def analyze_page_images(
        self,
        images: list[bytes],
        query: str,
    ) -> list[str]:
        """Analyze multiple images from a single page.

        Args:
            images: List of raw image bytes.
            query:  Query to guide each analysis.

        Returns:
            List of description strings, one per image.
        """
        return [self.analyze_page_image(img, query) for img in images]

    @staticmethod
    def _fallback_description(query: str) -> str:
        return (
            f"[Visual content detected — model unavailable. "
            f"Query attempted: '{query}'. "
            f"Upgrade to a GPU environment or use the 7B model for full analysis.]"
        )

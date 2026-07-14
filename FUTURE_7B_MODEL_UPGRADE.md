# 🔭 Future Upgrade: Qwen2.5-VL 7B Model Roadmap

> **Purpose**: This document defines the exact steps, hardware requirements, and code changes
> needed to upgrade the multimodal analysis agent from **Qwen2.5-VL-2B-Instruct** (current)
> to **Qwen2.5-VL-7B-Instruct** (target) when higher hardware capacity is available.
>
> **Current Model**: `Qwen/Qwen2.5-VL-2B-Instruct`
> **Target Model**: `Qwen/Qwen2.5-VL-7B-Instruct`
> **Status**: ⏳ Pending hardware upgrade

---

## 📐 Hardware Requirements for 7B Upgrade

| Config | VRAM Required | Notes |
|---|---|---|
| **Full precision (fp32)** | ~28 GB | Requires A100 / dual 3090 |
| **Half precision (fp16)** | ~16 GB VRAM | RTX 3090, RTX 4090, A6000 |
| **4-bit quantized (BnB)** | ~8–10 GB VRAM | RTX 3080 / 4070 Ti, accessible |
| **CPU only (fp16 + offload)** | ~28 GB RAM | Slow inference, but runs without GPU |
| **CPU only (4-bit quantized)** | ~14–16 GB RAM | Most practical CPU path |

> [!IMPORTANT]
> The most accessible upgrade path without a new GPU is **4-bit quantization on CPU**.
> With ≥16 GB system RAM, `bitsandbytes` + `accelerate` handle this automatically.
> Inference will be slower (~20–60s per image) but fully functional.

---

## 🧱 Architecture of the 7B Upgrade

```
Current:  Qwen2.5-VL-2B-Instruct  →  ~4-6 GB VRAM / ~8 GB RAM
                                         ↓
Target:   Qwen2.5-VL-7B-Instruct  →  ~8-10 GB VRAM (4-bit) / ~16 GB RAM (CPU 4-bit)
```

The rest of the system remains **identical** — only `agents/multimodal_analyzer.py` changes.

---

## 🛠️ Code Changes Required

### 1. `agents/multimodal_analyzer.py` — Model ID

```python
# CURRENT (2B)
MODEL_ID = "Qwen/Qwen2.5-VL-2B-Instruct"

# CHANGE TO (7B)
MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"
```

That's the **only required change** for a straight swap. Everything else (loading code,
inference pipeline, API surface) is identical between 2B and 7B.

---

### 2. Loading Strategy by Hardware

#### Option A: GPU with ≥16 GB VRAM (fp16, fastest)
```python
from transformers import AutoModelForVision2Seq, AutoProcessor
import torch

MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"

model = AutoModelForVision2Seq.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float16,
    device_map="cuda",
)
processor = AutoProcessor.from_pretrained(MODEL_ID)
```

#### Option B: GPU with 8–10 GB VRAM (4-bit quantized, recommended)
```python
from transformers import AutoModelForVision2Seq, AutoProcessor, BitsAndBytesConfig
import torch

MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
)

model = AutoModelForVision2Seq.from_pretrained(
    MODEL_ID,
    quantization_config=bnb_config,
    device_map="auto",
)
processor = AutoProcessor.from_pretrained(MODEL_ID)
```

#### Option C: CPU only with ≥16 GB RAM (4-bit + CPU offload)
```python
from transformers import AutoModelForVision2Seq, AutoProcessor, BitsAndBytesConfig
import torch

MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16,
)

model = AutoModelForVision2Seq.from_pretrained(
    MODEL_ID,
    quantization_config=bnb_config,
    device_map="cpu",
    low_cpu_mem_usage=True,
)
processor = AutoProcessor.from_pretrained(MODEL_ID)
```

> [!NOTE]
> CPU-only 7B inference: expect **20–90 seconds per image** depending on processor speed.
> The 2B on CPU runs in ~5–15 seconds for comparison.

---

### 3. Additional Dependencies for 7B

Add to `requirements.txt`:
```
bitsandbytes>=0.43.0     # 4-bit quantization
accelerate>=0.27.0       # device_map and offloading (already listed)
```

Install with:
```bash
pip install bitsandbytes>=0.43.0
```

> [!CAUTION]
> `bitsandbytes` on Linux requires `libcudart` to be installed. On CPU-only machines, use
> `bitsandbytes-cpu` variant or the `llama.cpp` GGUF path as an alternative.

---

## 🔬 Alternative: GGUF / llama.cpp Path (Low-Memory CPU)

If bitsandbytes proves difficult on CPU-only, a GGUF-quantized version via `llama.cpp` is
the most memory-efficient path:

```bash
# Install llama-cpp-python with vision support
pip install llama-cpp-python[server]

# Download Qwen2.5-VL-7B Q4_K_M GGUF from HuggingFace
# (community quantizations available on HuggingFace Hub)
```

> [!NOTE]
> GGUF Q4_K_M for 7B requires ~5.5 GB disk + ~6–8 GB RAM. This is the most accessible
> path for CPU-only machines with 12–16 GB RAM.

---

## 📊 Expected Quality Improvement: 2B → 7B

| Task | 2B Score (est.) | 7B Score (est.) | Improvement |
|---|---|---|---|
| Chart description accuracy | ~70–75% | ~85–90% | +15% |
| Table data extraction | ~65–72% | ~82–88% | +16% |
| Complex diagram understanding | ~55–65% | ~78–85% | +20% |
| OCR-like text in images | ~75–80% | ~88–92% | +12% |

---

## 🗓️ Upgrade Checklist (When Hardware Is Ready)

- [ ] Verify available VRAM / RAM (`nvidia-smi` or `free -h`)
- [ ] Choose loading strategy: Option A / B / C / GGUF (from table above)
- [ ] Update `MODEL_ID` in `agents/multimodal_analyzer.py`
- [ ] Install `bitsandbytes>=0.43.0` if using Option B or C
- [ ] Run `python -c "from agents.multimodal_analyzer import MultimodalAnalyzer; m = MultimodalAnalyzer(); print('OK')"` to verify load
- [ ] Run `tests/test_agents.py` — multimodal tests should pass
- [ ] Re-run RAGAS evaluation (`python evaluation/evaluate.py`) to measure quality gain
- [ ] Update `PROGRESS.md` Session Log with hardware spec and results
- [ ] Update `README.md` to reflect active model

---

## 🔗 References

- [Qwen2.5-VL-7B on HuggingFace](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct)
- [Qwen2.5-VL-2B on HuggingFace](https://huggingface.co/Qwen/Qwen2.5-VL-2B-Instruct)
- [BitsAndBytes Quantization Docs](https://huggingface.co/docs/bitsandbytes)
- [Accelerate Device Map Docs](https://huggingface.co/docs/accelerate/usage_guides/big_modeling)

---

*When you upgrade, update the **Current Model** and **Status** fields at the top of this file.*

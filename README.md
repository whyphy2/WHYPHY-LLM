# `mini-llm`: Mini-LLM Hemat Memori dari Nol (PyTorch)

Proyek pembelajaran & eksperimen membangun **Large Language Model (LLM) modern dari nol** tanpa wrapper *black-box* (tanpa Hugging Face `Trainer`/`AutoModel`), dirancang agar hemat memori saat training di **Apple M2 16 GB** dan dapat dijalankan sangat ringan di **PC berspesifikasi rendah (CPU-only, RAM 4–8 GB)**.

## Peta Membaca Kode (Urutan Belajar Cara Kerja LLM)

Setiap file di `src/mini_llm/` memiliki satu tanggung jawab yang jelas dan bisa dibaca berurutan dari atas ke bawah:

1. `src/mini_llm/tokenizer.py` — **Byte-Level BPE Tokenizer** dari nol (ruang ID eksplisit: `0..6` special tokens, `7..262` byte UTF-8, `263..vocab-1` merge BPE; nol `<unk>`).
2. `src/mini_llm/model.py` — **Arsitektur Transformer Modern Hemat Memori**:
   - `RMSNorm` (pre-norm tanpa bias)
   - `RoPE` berbasis `cos`/`sin` riil (aman 100% di Apple MPS, CUDA, dan CPU)
   - `CausalGroupedQueryAttention` (**GQA** memangkas memori KV-cache 3–4x + **jalur ganda**: kernel `SDPA` cepat saat training & rumus manual `QK^T / sqrt(d)` untuk belajar/inspeksi)
   - `SwiGLU` feed-forward network
   - **Weight Tying** (berbagi bobot antara embedding input & output `lm_head`)
3. `src/mini_llm/data.py` — Pengunduhan streaming hemat disk (< 1.5 GB), konverter `TinyStoriesInstruct` menjadi percakapan natural & 2-turn, `uint16` `memmap` loader, dan **assistant-only loss masking** untuk SFT.
4. `src/mini_llm/train.py` — Loop **Pretraining** (Tahap 1) & **Chat SFT** (Tahap 2) dengan AdamW, cosine LR, gradient accumulation, resume, dan penyimpanan aman saat Ctrl+C.
5. `src/mini_llm/quantize.py` — **Kuantisasi INT8 per-channel dari nol** (`QuantizedLinear` & `QuantizedTiedEmbedding` yang mempertahankan weight tying, menyusutkan ukuran file & RAM bobot ~4x) + checkpoint mandiri aman (`weights_only=True`).
6. `src/mini_llm/generate.py` & `src/mini_llm/inspect_tools.py` — Sampling autoregressive dengan KV-cache, chat multi-turn dengan *sliding-turn eviction*, dan 5 mode inspeksi ASCII di terminal.

## Preset Ukuran Model

| Preset | Parameter | Bobot FP32 | Bobot INT8 | KV-Cache (FP16 / FP32) | Budget Pretrain | Kegunaan |
|---|---:|---:|---:|---|---|---|
| `micro` | ~0.5M | ~2.0 MB | ~0.5 MB | 64 KB / 128 KB | ~100K tok | Unit test & smoke test instan |
| `tiny` | **~5.2M** | ~20.8 MB | **~5.5 MB** | 0.8 MB / 1.6 MB | ~12M tok | Latihan cepat (~10–15 mnt di M2) & PC spek rendah |
| `small` | **~14.2M** | ~56.6 MB | **~15.0 MB** | 2.1 MB / 4.2 MB | ~45M tok | Kualitas cerita & chat lebih baik (~60–90 mnt di M2) |

## Instalasi

### macOS (Apple Silicon) / PC dengan GPU
```bash
uv sync --python 3.11 --dev
```

### PC Spek Rendah (Windows / Linux CPU-Only)
Agar tidak mengunduh wheel PyTorch CUDA (~2.5 GB), pasang PyTorch wheel CPU-only yang jauh lebih ringan:
```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install numpy pyarrow
pip install -e .
```
Untuk sekadar menjalankan `chat` atau `generate` dari satu file checkpoint mandiri (`sft_int8.pt`) yang sudah dilatih, `pyarrow` bahkan tidak diperlukan saat runtime (di-import *lazy* khusus perintah data).

## Alur Menjalankan dari Nol sampai Chat INT8

```bash
# 1. Unduh sampel TinyStories + streaming TinyStoriesInstruct (hemat disk)
uv run mini-llm prepare-data

# 2. Latih tokenizer Byte-Level BPE (4.096 token, dipakai bersama oleh tiny & small)
uv run mini-llm train-tokenizer --vocab-size 4096

# 3. Kompilasi dataset menjadi uint16 memmap & paket SFT
uv run mini-llm tokenize-data --vocab-size 4096

# 4. Tahap 1: Pretraining base model (mulai dari tiny ~10-15 mnt, atau small ~60-90 mnt)
uv run mini-llm pretrain --preset tiny
# (Jika terhenti / Ctrl+C, lanjutkan dengan --resume)

# 5. Tahap 2: Chat / Instruction SFT (assistant-only loss masking)
uv run mini-llm sft --checkpoint runs/tiny/best.pt

# 6. Kuantisasi ke INT8 dari nol + benchmark FP32 vs INT8 lintas subproses
uv run mini-llm quantize --checkpoint runs/tiny/sft_best.pt --val-data data/processed_v4096/sft_val.pt

# 7. Coba text completion (base model) & chat interaktif (INT8 di CPU/GPU)
uv run mini-llm generate --checkpoint runs/tiny/best.pt --prompt "Once upon a time, a brave"
uv run mini-llm chat --checkpoint runs/tiny/sft_best_int8.pt --inspect

# 8. Mode Inspeksi ("mengintip isi otak" model)
uv run mini-llm inspect tokens "Once upon a time, a tiny robot"
uv run mini-llm inspect next --checkpoint runs/tiny/best.pt "Once upon a time, a little"
uv run mini-llm inspect attn --checkpoint runs/tiny/best.pt "Lily lost her red ball"
uv run mini-llm inspect history runs/tiny/metrics.jsonl
uv run mini-llm inspect memory --checkpoint runs/tiny/sft_best.pt --quantized runs/tiny/sft_best_int8.pt
```

## Pengujian Otomatis

```bash
uv run pytest -v
```

# `WHYPHY-LLM` (`mini-llm`): Mini-LLM Hemat Memori dari Nol (PyTorch)

Repositori pembangunan **Large Language Model (LLM) modern 100% dari nol** tanpa wrapper *black-box* (tanpa Hugging Face `Trainer`/`AutoModel`), hemat memori saat dilatih di **Apple M2 16 GB**, dan berjalan super ringan di **PC spek rendah (CPU-only, RAM 4–8 GB)** lewat kuantisasi INT8 tulis sendiri.

Mencakup dua edisi yang saling kompatibel penuh:
- **Proyek 1 (`v1` — Stories Edition):** Fondasi LLM dari nol (BPE, RMSNorm, RoPE, GQA + KV-cache, SwiGLU, Weight Tying, Pretrain + Chat SFT, INT8, 5 mode inspeksi ASCII) pada `TinyStories`.
- **Proyek 2 (`v2` — 100% Self-Made Code Edition):** **Nol bobot pihak ketiga & nol unduhan dataset publik!** Dataset 100% buatan sendiri & terverifikasi otomatis lintas **Python, JavaScript, TypeScript, dan SQL** dengan penjelasan **bilingual (Bahasa Indonesia + Inggris)**, ditambah **Code-Aware BPE + FIM (*Fill-in-the-Middle*)**, **QK-Norm**, *length-bucketed SFT*, impor kode lokal, dan evaluator kode otomatis (`eval-code`).

## Peta Membaca Kode (Urutan Belajar)

1. `src/mini_llm/tokenizer.py` — Byte-Level BPE dari nol (v1: 7 special token; v2 `code`: 10 special token termasuk `<|fim_prefix|>`, `<|fim_suffix|>`, `<|fim_middle|>`, dipercepat dengan *lazy max-heap* `heapq`).
2. `src/mini_llm/model.py` — Transformer modern: `RMSNorm`, **QK-Norm** opsional, `RoPE` riil (aman MPS/CUDA/CPU), `CausalGroupedQueryAttention` (GQA + KV-cache + jalur ganda SDPA/manual), `SwiGLU`, dan Weight Tying.
3. `src/mini_llm/self_code_textbook.py` & `src/mini_llm/self_code_data.py` — Dataset kode 100% offline: ~120+ pelajaran buku teks tulisan tangan (ID/EN), *compositional synthesizer* 12 keluarga × 12 domain dengan *domain-level holdout* (`recipes`/`workouts` khusus validasi), verifikasi `ast.parse()` + eksekusi, FIM 50% PSM, dan `import-local-code`.
4. `src/mini_llm/train.py` — Pretraining & *length-bucketed* SFT dengan *assistant-only loss masking*, 10% FIM replay, resume, dan penyimpanan aman Ctrl+C.
5. `src/mini_llm/quantize.py` — Kuantisasi INT8 per-channel dari nol (`QuantizedLinear` & `QuantizedTiedEmbedding`) + checkpoint mandiri aman (`weights_only=True`).
6. `src/mini_llm/generate.py`, `src/mini_llm/eval_code.py`, & `src/mini_llm/inspect_tools.py` — KV-cache generation, `generate_fim()`, chat multi-turn bilingual, evaluator kode ber-sandbox AST ketat, dan 5 mode inspeksi ASCII.

## Preset Ukuran Model

| Preset | Domain | Parameter | QK-Norm | Bobot FP32 | Bobot INT8 | KV-Cache (FP16 / FP32) | Budget Pretrain |
|---|---|---:|:---:|---:|---:|---|---|
| `micro` | v1 Stories | 500.352 | Tidak | 1,91 MiB | 0,49 MiB | 64 / 128 KiB | 100K tok |
| `tiny` | v1 Stories | 5.205.248 | Tidak | 19,86 MiB | 5,01 MiB | 0,75 / 1,50 MiB | 12M tok |
| `small` | v1 Stories | 14.162.304 | Tidak | 54,02 MiB | 13,59 MiB | 2,00 / 4,00 MiB | 45M tok |
| `code-micro` | v2 Code | 500.480 | Ya | 1,91 MiB | 0,49 MiB | 128 / 256 KiB | 100K tok |
| `code-nano` | v2 Code | 2.361.280 | Ya | 9,01 MiB | **2,28 MiB** | 0,50 / 1,00 MiB | 6M tok |
| `code-tiny` | v2 Code | 5.205.632 | Ya | 19,86 MiB | **5,01 MiB** | 1,13 / 2,25 MiB | 12M tok |

## Instalasi

### macOS (Apple Silicon) / PC dengan GPU
```bash
uv sync --python 3.11 --dev
```

### PC Spek Rendah (Windows / Linux CPU-Only)
```bash
python -m venv .venv
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install numpy pyarrow
pip install -e .
```

## Alur Proyek 2: `WHYPHY-LLM v2` (100% Offline, 4 Bahasa + Bilingual ID/EN)

```bash
# 1. Buat dataset kode 100% buatan sendiri & terverifikasi (offline, nol unduhan)
uv run mini-llm build-self-code-data --data-dir data/code

# (Opsional) Tambahkan file .py/.js/.ts/.sql milikmu sendiri
uv run mini-llm import-local-code --source /path/ke/proyekmu --data-dir data/code

# 2. Latih Code-Aware BPE tokenizer (4.096 token + 3 token FIM)
uv run mini-llm train-tokenizer --data-dir data/code --vocab-size 4096 --mode code

# 3. Tokenisasi dengan 50% PSM FIM + SFT bilingual (termasuk 10% FIM replay)
uv run mini-llm tokenize-code-data --data-dir data/code --vocab-size 4096 --max-seq-len 768

# 4. Tahap 1: Pretraining otak dari nol (~10-14 mnt di M2 GPU)
uv run mini-llm pretrain --preset code-tiny --data-dir data/code

# 5. Tahap 2: Bilingual Code Chat SFT (~6-10 mnt di M2 GPU)
uv run mini-llm sft --checkpoint runs/code-tiny/best.pt --data-dir data/code

# 6. Kuantisasi ke INT8 (~5,09 MiB) + benchmark FP32 vs INT8
uv run mini-llm quantize --checkpoint runs/code-tiny/sft_best.pt --out runs/code-tiny/sft_int8.pt --val-data data/code/processed_v4096/sft_val.pt

# 7. Evaluasi kode otomatis (4-lang PPL, Python AST + sandbox, delimiter JS/TS/SQL, FIM)
uv run mini-llm eval-code --checkpoint runs/code-tiny/sft_int8.pt --device cpu

# 8. Coba Chat Bilingual (ID/EN) & Fill-in-the-Middle autocomplete!
uv run mini-llm chat --checkpoint runs/code-tiny/sft_int8.pt --device cpu --inspect
uv run mini-llm complete-fim --checkpoint runs/code-tiny/sft_int8.pt --prefix "# Language: python\ndef sum_even(nums: list[int]) -> int:\n    " --suffix "\n    return total"
```

## Alur Proyek 1: Stories Edition (`v1`)

```bash
uv run mini-llm prepare-data
uv run mini-llm train-tokenizer --vocab-size 4096 --mode v1
uv run mini-llm tokenize-data --vocab-size 4096
uv run mini-llm pretrain --preset tiny
uv run mini-llm sft --checkpoint runs/tiny/best.pt
uv run mini-llm quantize --checkpoint runs/tiny/sft_best.pt --out runs/tiny/sft_int8.pt --val-data data/processed_v4096/sft_val.pt
uv run mini-llm chat --checkpoint runs/tiny/sft_int8.pt --device cpu --inspect
```

## Pengujian Otomatis

```bash
uv run pytest -v
```

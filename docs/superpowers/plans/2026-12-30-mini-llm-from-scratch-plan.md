# Rencana Implementasi Proyek 1: Mini-LLM Hemat Memori dari Nol (`mini-llm`)

**Tanggal:** 2026-12-30  
**Referensi Desain:** [2026-12-30-mini-llm-from-scratch-design.md](../specs/2026-12-30-mini-llm-from-scratch-design.md)  
**Workspace:** `/Volumes/Storage/Research LLM`

---

## Ringkasan Persetujuan Prasyarat (Sebelum Mulai Eksekusi)

Sesuai aturan keamanan global, implementasi dimulai setelah pengguna menyetujui:
1. **Inisialisasi Git** lokal di `/Volumes/Storage/Research LLM` (tanpa remote/push).
2. **Pembuatan virtual environment lokal proyek (`.venv`)** menggunakan Python 3.11 yang sudah terpasang via `uv`, serta instalasi paket minimal khusus di dalam `.venv` proyek:
   - Runtime: `torch`, `numpy`, `pyarrow`
   - Dev/Testing: `pytest`
   - *(Semua sisanya — HTTP download, regex pra-tokenisasi, CLI, dan pengukuran RAM lintas-OS — memakai pustaka standar Python agar sangat ringan.)*

---

## Urutan Eksekusi Bertahap (TDD per Modul)

Setiap tugas di bawah memiliki tanggung jawab tunggal, tes otomatis yang memverifikasi kontrak desain, dan pengecekan langsung sebelum lanjut ke tugas berikutnya.

### Task 1: Bootstrap Proyek, `config.py`, dan `device.py`
- **File:** `pyproject.toml`, `.gitignore`, `src/mini_llm/__init__.py`, `src/mini_llm/config.py`, `src/mini_llm/device.py`, `tests/test_config_device.py`
- **Cakupan:**
  - Siapkan struktur proyek `src/` layout dengan entrypoint `mini-llm = "mini_llm.cli:main"` dan `.gitignore` (`data/`, `runs/`, `.venv/`, cache Python).
  - `config.py`: dataclass `ModelConfig`, `TrainConfig`, `SFTConfig`, preset `micro` (0.5M), `tiny` (5.2M), `small` (14.2M), plus serialisasi `to_dict()`/`from_dict()` murni tipe primitif.
  - `device.py`: deteksi otomatis `cuda` → `mps` → `cpu`, kebijakan presisi aman (MPS default `float32`, opt-in `bf16` terverifikasi), seeding deterministik, dan pengukuran RSS lintas-OS (`resource.getrusage` macOS bytes / Linux KB, `ctypes` `GetProcessMemoryInfo` Windows).
- **Verifikasi:** `uv run pytest tests/test_config_device.py` lulus (validasi rumus dimensi preset, round-trip primitif, deteksi device, dan pengukuran RSS > 0).

### Task 2: Byte-Level BPE Tokenizer dari Nol (`tokenizer.py`)
- **File:** `src/mini_llm/tokenizer.py`, `tests/test_tokenizer.py`
- **Cakupan:**
  - Ruang ID eksak: `0..6` special tokens (`<|pad|>`, `<|bos|>`, `<|eos|>`, `<|system|>`, `<|user|>`, `<|assistant|>`, `<|eot|>`), `7..262` byte UTF-8 mentah (`byte + 7`), `263..vocab_size-1` merge BPE.
  - Pra-tokenisasi dengan `re` bawaan Python (kata dengan spasi awal menempel, angka, tanda baca, `\n`).
  - Pelatihan BPE deterministik berbasis frekuensi potongan unik + pemecah seri leksikografis.
  - `encode(text, allow_special=False)` dengan memoization cache per potongan kata, `decode(ids, skip_special=False)`, `inspect_tokens(text)`, dan simpan/muat JSON (`to_dict`/`from_dict`/`save`/`load`).
- **Verifikasi:** `uv run pytest tests/test_tokenizer.py` lulus (round-trip ASCII/Unicode/emoji/newline, nol `<unk>`, keamanan `allow_special=False`, determinisme, dan JSON round-trip).

### Task 3: Arsitektur Transformer Modern Hemat Memori (`model.py`)
- **File:** `src/mini_llm/model.py`, `tests/test_model.py`
- **Cakupan:**
  - `RMSNorm` (komputasi internal `float32`, tanpa bias).
  - `RoPE` berbasis `cos`/`sin` riil (`rotate_half`, aman 100% di Apple MPS, mendukung offset `start_pos` untuk KV-cache).
  - `KVCache` per layer berbentuk `(B, n_kv_heads, seq_len, head_dim)`.
  - `CausalGroupedQueryAttention` (`bias=False`) dengan **jalur ganda**: `F.scaled_dot_product_attention` sebagai default cepat & hemat memori, serta rumus manual eksplisit `QK^T / sqrt(d) + causal_mask + softmax @ V` saat `return_attentions=True` atau `manual_attn=True`.
  - `SwiGLU` (`bias=False`), `TransformerBlock` (Pre-Norm + opsional `torch.utils.checkpoint`), dan `MiniLLM` (Weight Tying `tok_emb` & `lm_head`, skala inisialisasi proyeksi residual `0.02 / sqrt(2 * n_layers)`).
- **Verifikasi:** `uv run pytest tests/test_model.py` lulus:
  - Jumlah parameter eksak: `micro` = 500.352, `tiny` = 5.205.248, `small` = 14.162.304.
  - Weight tying aktif (`tok_emb.weight is lm_head.weight`).
  - Ekuivalensi numerik SDPA vs manual attention (`atol=1e-5`).
  - Ekuivalensi forward penuh vs decoding KV-cache token-per-token (`atol=1e-5`).
  - Gradient flow normal dan dengan `grad_checkpoint=True` di CPU (serta sanity check MPS bila tersedia).

### Task 4: Kuantisasi INT8 dari Nol & Checkpoint Mandiri (`quantize.py`)
- **File:** `src/mini_llm/quantize.py`, `tests/test_quantize.py`
- **Cakupan:**
  - `quantize_per_channel_int8`: symmetric per-channel INT8 dengan guard baris nol `clamp_min(1e-8)` dan skala `float16`.
  - `QuantizedLinear` (simpan `int8` + `scale`, dekuantisasi saat forward).
  - `QuantizedTiedEmbedding` (satu buffer `int8` + `scale` per-baris token dipakai bersama oleh embedding lookup dan `lm_head`, menjaga weight tying tetap utuh; `RMSNorm` tetap `float32`).
  - Helper checkpoint mandiri `save_checkpoint` / `load_checkpoint` (hanya tipe primitif + tensor agar lulus `torch.load(..., weights_only=True)`, menyematkan `model_config`, `stage`, `quantization`, dan `tokenizer`).
- **Verifikasi:** `uv run pytest tests/test_quantize.py` lulus (uji baris nol tanpa NaN, penyusutan bobot ~4x → `tiny` ~5.5 MB / `small` ~15 MB, batas error logit FP32 vs INT8, dan round-trip `weights_only=True`).

### Task 5: Pipeline Data Streaming, Konverter SFT `1A`, & `memmap` (`data.py`)
- **File:** `src/mini_llm/data.py`, `tests/test_data.py`
- **Cakupan:**
  - Import `pyarrow` secara *lazy* hanya saat membaca Parquet.
  - `prepare_pretrain_data`: unduh hanya shard Parquet pertama `roneneldan/TinyStories` (~249 MB) dan ambil hingga `--max-stories` (default 180.000), pisah train/val.
  - `prepare_sft_data`: streaming HTTP langsung `TinyStories-Instruct-train.txt` dan tutup koneksi otomatis setelah `--max-sft` (default 25.000) blok valid terkumpul (menghindari unduhan penuh 2.66 GB).
  - Konverter `1A`: ~65% prompt natural single-turn (tulis cerita dari kata/fitur/ringkasan + balik cerita → ringkasan) dan ~35% percakapan **2-turn** sintetis (minta cerita → minta ringkasan/poin penting).
  - Formatter chat dengan `\n` eksplisit + `loss_mask` (hanya menghitung loss pada isi jawaban asisten + `<|eot|>` penutup, memasker `<|bos|>`, `<|system|>`, `<|user|>`, `<|assistant|>\n`, `<|pad|>`, `<|eos|>` dengan `-100`).
  - Penulis & loader `uint16` `memmap` untuk pretraining (`<|bos|> + story + <|eos|>`) serta dataset SFT yang membuang contoh `> max_seq_len` dan memakai dynamic right-padding per batch.
- **Verifikasi:** `uv run pytest tests/test_data.py` lulus (parser blok Instruct, konverter 1A single-turn & 2-turn, batas eksak loss mask, pembuangan contoh > `max_seq_len`, dan pembacaan `memmap`).

### Task 6: Loop Training 2 Tahap (`train.py`)
- **File:** `src/mini_llm/train.py`, `tests/test_train.py`
- **Cakupan:**
  - AdamW (weight decay 2D only), cosine LR dengan linear warmup terikat `max_steps` (dari token budget preset), gradient accumulation, gradient clipping `1.0`, pencatatan `metrics.jsonl` mode append, penanganan `SIGINT` (Ctrl+C) untuk simpan `latest.pt`.
  - `run_pretrain`: evaluasi val berkala + sampel teks, simpan `best.pt` (bobot saja) & `latest.pt` (resumable dengan optimizer/step/RNG), dukungan `--resume`.
  - `run_sft`: muat checkpoint pretraining, LR lebih kecil, `dropout=0.05`, dynamic-padded SFT batch + proteksi batch kosong, simpan `sft_best.pt` & `sft_latest.pt`, dukungan `--resume`.
- **Verifikasi:** `uv run pytest tests/test_train.py` lulus (pretraining `micro` menurunkan loss, uji `--resume`, SFT `micro` menurunkan masked loss tanpa NaN, checkpoint termuat dengan `weights_only=True`).

### Task 7: Generasi Teks, Chat Multi-Turn, & Mode Inspeksi (`generate.py`, `inspect_tools.py`)
- **File:** `src/mini_llm/generate.py`, `src/mini_llm/inspect_tools.py`, `tests/test_generate_inspect.py`
- **Cakupan:**
  - `generate.py`: sampling autoregressive dengan KV-cache (`temperature`, `top_k`, `top_p`), berhenti pada `<|eot|>`/`<|eos|>`, hook statistik untuk `chat --inspect`, serta `ChatSession` yang menjaga batas 512 token dengan memangkas giliran `(user, assistant)` tertua sambil mempertahankan `<|system|>`.
  - `inspect_tools.py`: `tokens`, `next` (dengan `<|bos|>` + bar peluang top-k), `attn` (ASCII heatmap via manual attention, default layer terakhir rata-rata head), `history` (kurva loss ASCII murni), dan `memory` (benchmark FP32 vs INT8 via **subproses terpisah** untuk peak RSS jujur + ukuran bobot + tok/s + opsional perplexity).
- **Verifikasi:** `uv run pytest tests/test_generate_inspect.py` lulus (determinisme sampling, stop `<|eot|>`, sliding-turn eviction mempertahankan `<|system|>`, dan validasi output 5 mode inspeksi).

### Task 8: CLI Terpadu (`cli.py`), Dokumentasi (`README.md`), & Smoke Test End-to-End
- **File:** `src/mini_llm/cli.py`, `README.md`, `tests/test_cli_e2e.py`
- **Cakupan:**
  - CLI `argparse` untuk seluruh 13 subperintah sesuai §5.2g desain.
  - `README.md`: peta belajar urutan membaca modul, panduan langkah-demi-langkah (`tiny` & `small`), serta panduan instalasi PyTorch CPU-only untuk PC spek rendah Windows/Linux.
  - Smoke test end-to-end penuh lewat CLI memakai korpus mini sintetis dan preset `micro` (dari `train-tokenizer` → `tokenize-data` → `pretrain` → `sft` → `quantize` → `generate` → semua perintah `inspect`) termasuk memastikan `pyarrow` tidak ter-import pada perintah inferensi.
- **Verifikasi:** Seluruh `uv run pytest -v` lulus 100%, termasuk smoke test CLI end-to-end dan verifikasi checkpoint INT8 berjalan mandiri di CPU.

### Task 9: Kalibrasi & Latihan Nyata Pertama (`tiny`) di Apple M2 *(Setelah seluruh tes lulus)*
- Mengunduh data streaming (`prepare-data`), melatih tokenizer 4.096 token (`train-tokenizer`), mengonversi data (`tokenize-data`), lalu menjalankan training nyata preset **`tiny` (~5.2M, ~10–15 menit di M2)** → SFT → kuantisasi INT8 → benchmark memori FP32 vs INT8 + uji chat nyata, sekaligus melaporkan penggunaan disk aktual agar dipastikan jauh di bawah batas 1.5 GB.
- Setelah `tiny` terbukti sehat dan kamu puas melihat hasilnya, kita bisa langsung lanjut melatih preset **`small` (~14.2M, ~60–90 menit)** kapan pun kamu siap.

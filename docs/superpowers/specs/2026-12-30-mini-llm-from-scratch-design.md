# Desain Proyek 1: Mini-LLM Hemat Memori dari Nol (`mini-llm`)

**Tanggal:** 2026-12-30  
**Status:** Disetujui pengguna (termasuk pilihan `1A` dan `2A`)  
**Workspace:** `/Volumes/Storage/Research LLM`

---

## 1. Tujuan & Alasan (*Intent & Why*)

Proyek ini adalah **Proyek 1 dari 2 proyek berurutan** (Proyek 2 — Asisten AI pribadi harian untuk ngoding, modeling, dan pembuatan gambar — akan dirancang terpisah setelah Proyek 1 selesai).

Tujuan utama Proyek 1 adalah **memahami cara kerja LLM secara nyata dari dalam** dengan membangun dan melatih sendiri sebuah model bahasa mini dari nol, mulai dari teks mentah hingga menjadi chatbot sederhana. Selain itu, model dan seluruh pipeline-nya dirancang **hemat memori dan lintas perangkat** sehingga dapat dilatih dengan nyaman di Mac Apple M2 (16 GB RAM) sekaligus dijalankan secara ringan di PC berspesifikasi rendah (Windows/Linux/Mac, CPU-only, RAM 4–8 GB).

---

## 2. Goals, Non-Goals, dan Anti-Goals

### Goals (Target Keberhasilan)
1. **Seluruh komponen inti LLM ditulis sendiri dan mudah dibaca:**
   - Tokenizer Byte-Level BPE (pelatihan kosakata, encode/decode, special tokens).
   - Arsitektur Transformer Decoder modern hemat memori (RMSNorm, RoPE, Grouped-Query Attention/GQA, SwiGLU, Weight Tying, KV-cache).
   - Pipeline training 2 tahap: **Pretraining** (base model pelanjut teks) → **Supervised Fine-Tuning / SFT** (chat & instruksi dengan *assistant-only loss masking*).
   - **Kuantisasi INT8** tulis sendiri untuk menyusutkan ukuran file & RAM bobot model saat inferensi di PC spek rendah.
2. **Alat belajar & interaksi via CLI terminal:**
   - Kode Python modular yang terpisah rapi per tanggung jawab.
   - CLI interaktif untuk menjalankan tiap tahap, text completion, chat multi-turn, dan **mode inspeksi** (pecahan token, kurva loss ASCII, probabilitas top-k kata berikutnya, ringkasan attention, serta profil penggunaan memori).
3. **Hasil model yang terukur dan masuk akal:**
   - Base model mampu melanjutkan cerita Bahasa Inggris dengan tata bahasa yang koheren.
   - SFT model mampu merespons instruksi cerita natural dan percakapan 2-turn sederhana (misalnya minta cerita lalu minta ringkasan/pesan moralnya) dalam kosakata TinyStories.
   - Versi INT8 menyusutkan ukuran file & RAM bobot ~4x (portabel dalam satu file checkpoint mandiri) dan berjalan ringan di CPU PC spek rendah dengan selisih perplexity yang terukur.

### Non-Goals (Bukan Target Proyek Ini)
- Tidak menggantikan LLM skala besar untuk ngoding harian, modeling, atau pembuatan gambar (cakupan Proyek 2).
- Tidak membangun antarmuka web/GUI atau Jupyter notebook pada fase ini (fokus CLI terminal).
- Tidak melatih Bahasa Indonesia atau multimodal pada fase pertama (meski tokenizer byte-level mendukung seluruh teks UTF-8 bila suatu saat dilatih ulang).
- Tidak mencakup alignment lanjutan seperti RLHF / DPO / PPO.

### Anti-Goals (Dianggap Gagal Meski Secara Teknis Berjalan)
- Menggunakan wrapper training "kotak hitam" (seperti Hugging Face `AutoModelForCausalLM`, `Trainer`, atau library `tokenizers` siap pakai untuk inti model) yang menyembunyikan cara kerja LLM.
- Boros RAM atau storage: melebihi batas ~3–5 GB total data + checkpoint, OOM saat training di M2 16 GB, atau terlalu berat dijalankan di PC CPU spek rendah (RAM 4–8 GB).
- Kode monolitik yang sulit dibaca atau tidak jelas batas tanggung jawab tiap modulnya.

---

## 3. Batasan & Lingkungan (*Constraints*)

| Aspek | Batasan | Sumber |
|---|---|---|
| Mesin utama (training) | Apple M2, 16 GB Unified Memory, sisa disk **34 GB** di `/Volumes/Storage` | Hasil cek hardware |
| Target jalankan (inferensi) | Berjalan ringan di **PC spek rendah** (Windows/Linux/Mac, CPU-only, RAM 4–8 GB) | Keputusan pengguna |
| Anggaran storage | Total data mentah + binary `memmap` + checkpoint + model INT8 dijaga **< 1.5 GB** (batas maksimal 3–5 GB) | Disetujui pengguna + kebijakan streaming kami |
| Anggaran waktu training | Berbasis *token budget* per preset: `micro` < 10 dtk (CPU); `tiny` ~10–15 menit (M2); `small` ~60–90 menit pretrain & ~10–25 menit SFT (M2), mendukung pause & resume | Disetujui pengguna + kalibrasi kami |
| Anggaran memori | Training `small` puncak RAM < 4 GB (`tiny` < 1.5 GB); Inferensi INT8 bobot ~5.5–15 MB, total RSS proses < 512 MB di CPU | Usulan kami |
| Environment & Dependensi | Python 3.11 via `uv` (venv lokal proyek). Dependensi inti minimal: `torch`, `numpy`, `pyarrow` (dev: `pytest`). **Tidak diinstal sebelum izin eksplisit pengguna.** README menyertakan instruksi wheel PyTorch CPU-only untuk PC Windows/Linux agar tidak mengunduh wheel CUDA ~2.5 GB. | Hasil cek environment + aturan global |

---

## 4. Pendekatan yang Dipertimbangkan (*Approaches*)

Kami menyisihkan wrapper *black-box* (Hugging Face `Trainer` — melanggar tujuan belajar) dan pure NumPy CPU (terlalu lambat untuk training model yang koheren), lalu mengevaluasi 3 pendekatan nyata:

### Pendekatan 1: PyTorch + Arsitektur LLM Modern Hemat Memori *(Dipilih)*
- **Ringkasan:** Membangun tokenizer BPE, Transformer modern (RMSNorm, RoPE, GQA, SwiGLU, Weight Tying, KV-cache), pipeline pretraining + SFT, dan kuantisasi INT8 dengan PyTorch mentah, deteksi perangkat otomatis `cuda` → `mps` → `cpu`.
- **Kelebihan:** Lintas platform penuh (Mac M2, PC GPU, maupun PC spek rendah CPU-only), mengajarkan arsitektur LLM modern sekaligus teknik hemat memori nyata (GQA, Weight Tying, `memmap`, INT8), dan memakai standar ekosistem PyTorch.
- **Kekurangan:** Blok perhatian modern (RoPE + GQA) sedikit lebih rinci dibanding GPT-2 klasik; memori PyTorch `mps` tidak seefisien MLX untuk model miliaran parameter (namun sangat lega di 5M–15M parameter).

### Pendekatan 2: Apple MLX Native + Arsitektur LLM Modern *(Ditolak)*
- **Kelebihan:** Manajemen unified memory Apple Silicon sangat mulus.
- **Alasan ditolak:** Eksklusif Apple Silicon Mac—tidak bisa berjalan di PC Windows/Linux berspesifikasi rendah.

### Pendekatan 3: PyTorch + Arsitektur Klasik Minimalis ala GPT-2 *(Ditolak)*
- **Kelebihan:** Kode blok Transformer paling pendek untuk pembacaan pertama.
- **Alasan ditolak:** Tidak memiliki GQA untuk efisiensi KV-cache dan melewatkan komponen LLM modern (RoPE, RMSNorm, SwiGLU).

---

## 5. Arsitektur & Keputusan Desain

### 5.1 Ringkasan Keputusan Pengguna
- **Fokus Proyek 1:** Mini-LLM dari nol untuk memahami cara kerja LLM dari dalam.
- **Cakupan pipeline:** 2 tahap bertahap — Base Model (pelanjut teks) → Chat/Instruction SFT.
- **Bahasa data awal:** Bahasa Inggris.
- **Strategi data SFT (Pilihan `1A`):** Konverter terstruktur mengubah `TinyStoriesInstruct` menjadi prompt percakapan natural + contoh percakapan **2-turn** sintetis, menjaga 100% konsistensi kosakata dengan pretraining.
- **Antarmuka:** Kode Python modular + CLI interaktif di terminal + mode inspeksi.
- **Efisiensi & portabilitas:** Hemat memori dan bisa berjalan di PC spek tidak terlalu tinggi.
- **Pendekatan:** Pendekatan 1 (PyTorch + Arsitektur Modern Hemat Memori).

### 5.2 Pilihan Desain & Kontrak Teknis *(Usulan / Pilihan Kami)*

> **Catatan sementara untuk Kuantisasi INT8 (Opsi `2A`):** Karena prioritas INT8 belum sempat dipilih pada konfirmasi terakhir, dokumen ini memakai rekomendasi kami **Opsi `2A`** (kuantisasi INT8 ditulis murni dari nol di PyTorch — menyusutkan ukuran file & RAM bobot ~4x, dengan ekspektasi eksplisit bahwa kecepatan tok/s di CPU setara atau sedikit lebih lambat dari FP32 biasa karena dekuantisasi per langkah). Pengguna dapat meminta perubahan ke **Opsi `2B`** (backend INT8 teroptimasi PyTorch demi kecepatan CPU) saat meninjau dokumen ini.

#### a) Preset Ukuran Model & Anggaran Token Training
Semua layer linear memakai **`bias=False`** (termasuk Q/K/V/O, SwiGLU, dan `lm_head`). Bobot output proyeksi residual (`W_o` dan `w_down`) diinisialisasi dengan skala `std = 0.02 / sqrt(2 * n_layers)`. Dropout `0.0` saat pretraining dan `0.05` saat SFT.

| Preset | `vocab` | `d_model` | `layers` | `heads / kv` | `d_ff` | `max_seq` | Parameter (Weight Tied) | Penghematan Weight Tying | Bobot FP32 | Bobot INT8 | KV-Cache (FP16 / FP32) | Budget Pretrain | Estimasi Waktu (M2) |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---|---|---|
| `micro` | 1.024 | 128 | 2 | 4 / 2 | 352 | 128 | 500.352 (~0.5M) | 20,8% | ~2.0 MB | ~0.5 MB | 64 KB / 128 KB | ~100K tok | < 10 dtk (CPU) |
| `tiny` | 4.096 | 256 | 6 | 8 / 2 (4x) | 688 | 512 | 5.205.248 (~5.2M) | 16,8% | ~20.8 MB | **~5.5 MB** | 0.8 MB / 1.6 MB | ~12M tok | ~10–15 mnt |
| `small` | 4.096 | 384 | 8 | 6 / 2 (3x) | 1.024 | 512 | 14.162.304 (~14.2M) | 10,0% | ~56.6 MB | **~15.0 MB** | 2.1 MB / 4.2 MB | ~45M tok | ~60–90 mnt |

#### b) Byte-Level BPE Tokenizer (`tokenizer.py`)
- **Ruang ID token eksplisit (tanpa tabrakan):**
  - `0..6`: 7 *special tokens* tetap:
    `0:<|pad|>`, `1:<|bos|>`, `2:<|eos|>`, `3:<|system|>`, `4:<|user|>`, `5:<|assistant|>`, `6:<|eot|>`.
  - `7..262`: 256 nilai byte UTF-8 mentah (`token_id = byte_value + 7`) — menjamin nol `<unk>` untuk teks UTF-8 apa pun.
  - `263..vocab_size-1`: token hasil penggabungan (*merges*) BPE yang dipelajari.
- **Pra-tokenisasi & determinisme:** Menggunakan `re` bawaan Python (memisah kata dengan spasi awal yang menempel seperti `" upon"`, angka, tanda baca, dan baris baru `\n`) agar tidak butuh dependensi regex eksternal. Pelatihan BPE bersifat deterministik (sampel teks tetap + seed tetap + pemecah seri leksikografis pada pasangan frekuensi sama) dan memakai *memoization cache* per potongan kata agar `tokenize-data` berjalan dalam hitungan detik.
- **Keamanan `encode()`:** `encode(text, allow_special=False)` secara default memperlakukan teks mentah pengguna sebagai byte biasa (mencegah injeksi `<|eot|>` saat chat); hanya internal formatter/template yang memanggil `allow_special=True`.
- **Berbagi antar preset:** Tokenizer dan data biner disimpan berdasarkan `vocab_size` (`runs/tokenizer_v4096.json` dan `data/processed_v4096/`) sehingga `tiny` dan `small` berbagi satu tokenizer & dataset tanpa menggandakan storage.

#### c) Arsitektur Transformer Modern Hemat Memori (`model.py`)
- **Embedding + Weight Tying:** `tok_emb.weight` berbagi tensor langsung dengan `lm_head.weight`.
- **RMSNorm (Pre-Norm):** Tanpa bias, selalu dijalankan pada akurasi stabil (`float32` internal lalu cast kembali).
- **RoPE (MPS-safe):** Diimplementasikan murni dengan matriks `cos`/`sin` bernilai riil (`rotate_half`), **bukan** `torch.view_as_complex`, agar aman 100% di Apple MPS, CUDA, dan CPU.
- **Dual-Path Grouped-Query Attention (GQA) + KV-Cache:**
  - Jalur default (training & inferensi cepat): menggunakan `F.scaled_dot_product_attention` bawaan PyTorch (menghemat ~800 MB RAM aktivasi dan ~1.5–2x lebih cepat di M2).
  - Jalur manual eksplisit (edukasi & inspeksi): 5 baris rumus eksplisit `QK^T / sqrt(d_k) + causal_mask + softmax @ V` berada tepat di dalam kelas `Attention` yang sama, aktif otomatis saat `return_attentions=True` (untuk `inspect attn`) atau lewat flag `--manual-attn`, dan diuji ekuivalensi numeriknya lewat unit test.
- **SwiGLU MLP:** `w_down(silu(w_gate(x)) * w_up(x))`, `bias=False`.
- **Opsional Gradient Checkpointing:** Flag `--grad-checkpoint` membungkus tiap `TransformerBlock` dengan `torch.utils.checkpoint` untuk PC dengan RAM sangat ketat.

#### d) Data Pipeline, Konverter SFT `1A`, & Kontrak Template Chat (`data.py`)
- **Pengunduhan streaming (menjaga storage < 1.5 GB):**
  - Pretraining (`roneneldan/TinyStories`): mengunduh hanya **1 shard Parquet pertama** (~249 MB) dan membaca jumlah cerita sesuai budget (`--max-stories`, default 180.000 cerita ≈ ~50M token — cukup untuk budget `small` 45M token + split validasi).
  - SFT (`roneneldan/TinyStoriesInstruct`): **tidak** mengunduh penuh file `TinyStories-Instruct-train.txt` (2.66 GB), melainkan streaming HTTP langsung dan berhenti otomatis setelah `--max-sft` (default 25.000) blok valid terkumpul (~40 MB mentah).
- **Serialisasi Pretraining (`memmap`):**
  - Setiap cerita dikodekan secara eksplisit sebagai `<|bos|> + story_tokens + <|eos|>` lalu ditulis ke file datar `uint16` (`pretrain_train.bin`, `pretrain_val.bin`) yang dibaca dengan `numpy.memmap`.
- **Konverter `TinyStoriesInstruct` → Chat Natural & 2-Turn (`1A`):**
  - Parser memisahkan blok `TinyStoriesInstruct` (`Words:`, `Summary:`, `Features:`, `Random sentence:`, `Story:`) dan menghasilkan campuran deterministik:
    1. **Single-turn natural prompts (~65%):** memetakan metadata ke variasi prompt alami (*"Write a short story using these words: ..."*, *"Write a story about: ..."*, *"Summarize this story: ..."* secara terbalik dari `Story` → `Summary`).
    2. **Synthetic 2-turn conversations (~35%):** Turn 1 meminta cerita dari `Words`/`Features`, diikuti Turn 2 meminta ringkasan (*"Can you summarize that story in one or two sentences?"*) menggunakan field `Summary` asli dari blok yang sama, atau meminta cerita lanjutan/poin penting berdasarkan field yang tersedia.
- **Kontrak Template Chat & Loss Masking (Eksplisit hingga karakter `\n`):**
  ```text
  <|bos|><|system|>\nYou are a helpful storytelling assistant.<|eot|>\n<|user|>\n{turn1_prompt}<|eot|>\n<|assistant|>\n{turn1_response}<|eot|>\n<|user|>\n{turn2_prompt}<|eot|>\n<|assistant|>\n{turn2_response}<|eot|><|eos|>
  ```
  - **Loss Masking:** Target diset `ignore_index = -100` pada seluruh token `<|bos|>`, `<|system|>`, `<|user|>`, header `<|assistant|>\n`, `<|pad|>`, dan `<|eos|>` akhir. Loss **hanya** dihitung pada token isi jawaban asisten **beserta `<|eot|>` penutup tiap giliran asisten**.
  - **Stop token saat chat:** Generasi berhenti pada `<|eot|>` (dengan `<|eos|>` sebagai cadangan keamanan), sehingga Turn 1 tidak pernah bertabrakan dengan `<|eos|>` saat percakapan berlanjut ke Turn 2.
  - **Aturan panjang & padding SFT:** Contoh SFT yang melebihi `max_seq_len` (512 token) **dibuang (dropped)**—bukan dipotong—dan jumlahnya dilaporkan di log (mencegah `<|eot|>` terpotong maupun baris penuh `-100` penyebab `NaN` loss). Batch SFT memakai **dynamic right-padding** per batch dengan `<|pad|>`.
  - **Penanganan overflow konteks saat `chat` (> 512 token):** Jika riwayat percakapan mendekati batas 512 token, CLI membuang pasangan `(user, assistant)` tertua sambil mempertahankan `<|system|>`, memberi tahu pengguna di terminal (`[context trimmed: dropped oldest turn]`), lalu me-prefill ulang KV-cache secara bersih.

#### e) Training, Presisi Perangkat, Checkpoint Mandiri, & Resume (`device.py`, `train.py`)
- **Deteksi perangkat & presisi aman (`device.py`):**
  - Otomatis memilih `cuda` → `mps` → `cpu` (override via `--device`).
  - **Apple MPS default `float32`** (menghindari bug `GradScaler`/NaN FP16 pada MPS sementara puncak RAM `small` tetap < 2.5 GB), dengan opsi `--dtype bf16` yang diverifikasi dulu saat startup. CUDA memakai `bf16`/`fp16` autocast bila tersedia; CPU memakai `float32`.
- **Optimisasi & Jadwal (`train.py`):**
  - AdamW (weight decay hanya pada tensor 2D, tidak pada RMSNorm 1D), cosine LR schedule dengan linear warmup yang diikat pada `max_steps` (diturunkan dari token budget preset), gradient clipping `1.0`, dan *gradient accumulation* untuk micro-batch kecil.
  - SFT memakai learning rate ~1/5 hingga 1/10 pretraining selama 2 epoch (~4M–8M token, ~10–25 menit di M2).
- **Skema Checkpoint Mandiri & Aman (`weights_only=True`):**
  - Semua checkpoint hanya menyimpan tipe primitif Python + tensor (`model_config` dict, `stage`, `quantization` dict, `tokenizer` JSON dict ~200 KB, `model_state`) sehingga kompatibel dengan `torch.load(..., weights_only=True)` dan **satu file `sft_int8.pt` dapat langsung disalin dan dijalankan di PC spek rendah tanpa file tambahan**.
  - **Kebijakan disk checkpoint:** Hanya `latest.pt` yang menyimpan `optimizer_state`, `step`, `cursor`, dan RNG state (ditimpa di tempat); `best.pt`, `sft_best.pt`, dan `sft_int8.pt` hanya menyimpan bobot + metadata.
  - **Resume & Ctrl+C aman:** Flag `--resume` didukung di **`pretrain` maupun `sft`**, melampirkan log ke `metrics.jsonl` tanpa menimpa riwayat lama, serta menangkap `SIGINT` (Ctrl+C) untuk menyimpan `latest.pt` sebelum keluar.

#### f) Kuantisasi INT8 dari Nol & Pengukuran Memori Lintas-OS (`quantize.py`, `device.py`)
- **Weight-Only Symmetric Per-Channel INT8 (Opsi `2A`):**
  - `QuantizedLinear` untuk seluruh proyeksi Transformer: per baris output, `scale = max(|W_row|).clamp_min(1e-8) / 127.0` (`float16`), `W_q = round(clamp(W / scale, -127, 127)).to(int8)`. Dekuantisasi dilakukan saat forward pass.
  - `QuantizedTiedEmbedding` khusus bobot embedding yang di-tie dengan `lm_head`: kuantisasi per baris token (`int8` + `float16` scale) pada satu buffer bersama—lookup embedding hanya mendekuantisasi baris token yang diminta, sementara `lm_head` memakai buffer yang sama sehingga **weight tying tetap utuh** dan ukuran bobot INT8 benar-benar ~5.5 MB (`tiny`) / ~15.0 MB (`small`).
  - Bobot `RMSNorm` tetap disimpan dalam `float32`.
- **Benchmark jujur & lintas-OS:**
  - Pengukuran RAM mendukung macOS (`resource.getrusage` dalam bytes), Linux (`resource.getrusage` dalam KB), dan Windows (`ctypes` `GetProcessMemoryInfo` — tanpa crash dan tanpa dependensi eksternal).
  - Perbandingan memori FP32 vs INT8 pada `quantize` / `inspect memory` dijalankan dalam **subproses terpisah** agar angka peak RSS akurat (tidak tercampur high-water mark satu proses), ditambah rincian eksak ukuran tensor bobot (MB), kecepatan tok/s, dan selisih validation perplexity (opsional bila `--val-data` diberikan).

#### g) Antarmuka CLI & Mode Inspeksi (`cli.py`, `inspect_tools.py`, `generate.py`)
Dependensi data (`pyarrow`) di-import secara *lazy* hanya pada perintah data agar `chat`/`generate` tetap ringan (< 512 MB RSS).

```text
mini-llm prepare-data    [--max-stories 180000] [--max-sft 25000]
mini-llm train-tokenizer [--vocab-size 4096]
mini-llm tokenize-data   [--vocab-size 4096]
mini-llm pretrain        [--preset small] [--device auto] [--dtype auto] [--grad-checkpoint] [--manual-attn] [--resume]
mini-llm sft             [--checkpoint runs/small/best.pt] [--device auto] [--resume]
mini-llm quantize        [--checkpoint runs/small/sft_best.pt] [--out runs/small/sft_int8.pt] [--val-data data/processed_v4096/sft_val.pt]
mini-llm generate        [--checkpoint runs/small/best.pt] --prompt "Once upon a time" [--temp 0.8] [--top-k 40] [--top-p 0.9]
mini-llm chat            [--checkpoint runs/small/sft_int8.pt] [--inspect]
mini-llm inspect tokens  [--tokenizer runs/tokenizer_v4096.json | --checkpoint ...] "Once upon a time, a tiny robot"
mini-llm inspect next    --checkpoint runs/small/best.pt "Once upon a time, a little"
mini-llm inspect attn    --checkpoint runs/small/best.pt [--layer -1] [--head avg] "Lily lost her red ball"
mini-llm inspect history runs/small/metrics.jsonl
mini-llm inspect memory  --checkpoint runs/small/sft_best.pt [--quantized runs/small/sft_int8.pt]
```

**Kontrak tampilan inspeksi (terminal murni / pure-ASCII, tanpa `matplotlib`):**
- `inspect attn`: default menampilkan peta perhatian lapisan terakhir (`--layer -1`) yang dirata-ratakan antar head (`--head avg`), dengan opsi memilih layer & head spesifik.
- `inspect history`: kurva ASCII train/val loss, rata-rata tok/s, dan puncak RAM.
- `chat --inspect`: ringkasan ringkas per giliran (jumlah token input/output, rata-rata keyakinan top-1, top-5 untuk token pertama + token paling ragu/entropi tertinggi, tok/s, RAM)—tidak membanjiri layar untuk setiap token.

**Sketsa tampilan di terminal:**
```text
$ mini-llm inspect next --checkpoint runs/small/best.pt "Once upon a time, a little"
Prompt tokens (8): [1:<|bos|>] [512:"Once"] [389:" upon"] [274:" a"] [418:" time"] [51:","] [274:" a"] [609:" little"]

Top-5 next token candidates:
  1. " girl"   (38.4%)  ███████████████░░░░░  logit=11.42
  2. " boy"    (29.1%)  ███████████░░░░░░░░░  logit=11.14
  3. " dog"    (11.2%)  ████░░░░░░░░░░░░░░░░  logit=10.19
  4. " cat"    ( 8.6%)  ███░░░░░░░░░░░░░░░░░  logit= 9.92
  5. " bird"   ( 4.3%)  ██░░░░░░░░░░░░░░░░░░  logit= 9.23

$ mini-llm chat --checkpoint runs/small/sft_int8.pt
Loaded INT8 model (14.2M params | 15.0 MB weights | device=cpu)
Commands: /reset  /inspect on|off  /stats  /quit

You > Write a short story using the words: brave, lantern, forest.
AI  > Once upon a time, a brave little fox found a bright lantern near the dark forest...
[stats: 68 tokens | 18.4 tok/s | peak RAM: 192 MB]
```

### 5.3 Struktur Direktori & Modul *(Usulan kami)*
```text
/Volumes/Storage/Research LLM/
├── pyproject.toml
├── README.md
├── docs/
│   └── superpowers/specs/
│       └── 2026-12-30-mini-llm-from-scratch-design.md
├── src/mini_llm/
│   ├── __init__.py
│   ├── config.py          # Preset model (micro, tiny, small) & config training/SFT
│   ├── device.py          # Deteksi cuda/mps/cpu, precision aman, ukur RAM lintas-OS
│   ├── tokenizer.py       # Byte-level BPE dari nol (train, encode, decode, JSON)
│   ├── model.py           # RMSNorm, RoPE (cos/sin), Dual-Path GQA + KV-cache, SwiGLU, MiniLLM
│   ├── quantize.py        # Per-channel INT8: QuantizedLinear & QuantizedTiedEmbedding
│   ├── data.py            # Streaming HTTP download, konverter SFT 1A, memmap & dynamic-pad loader
│   ├── train.py           # Loop pretrain & SFT (AdamW, cosine LR, masking, resume, SIGINT save)
│   ├── generate.py        # Sampling (temp, top-k, top-p), KV-cache, sliding-turn trim, hook inspeksi
│   ├── inspect_tools.py   # Token breakdown, top-k, ASCII attention/loss, benchmark memori subproses
│   └── cli.py             # Entrypoint CLI (argparse bawaan Python)
├── tests/                 # Unit test & smoke test end-to-end (preset micro)
├── data/                  # (gitignored) sampel mentah & processed_v{vocab}/
└── runs/                  # (gitignored) tokenizer_v{vocab}.json, checkpoint, metrics, model INT8
```

---

## 6. Yang Diserahkan ke Tahap Perencanaan & Implementasi (*Left to the Builder*)

- Kalibrasi akhir hyperparameter default (learning rate awal, warmup ratio, micro-batch size, dan gradient accumulation steps) berdasarkan benchmark cepat pada Apple M2 16 GB dan CPU, sambil tetap memenuhi target waktu & puncak RAM di §3.
- Rincian implementasi parser & variasi template prompt pada konverter `TinyStoriesInstruct` (`1A`) agar distribusi single-turn dan 2-turn seimbang dan bersih.
- Desain lengkap suite pengujian otomatis (`tests/`): round-trip BPE & proteksi special tokens, ekuivalensi numerik SDPA vs manual attention, ekuivalensi KV-cache vs full forward, ketepatan loss masking SFT (termasuk bebas `NaN`), akurasi dekuantisasi INT8 + weight tying, serta smoke test end-to-end penuh menggunakan preset `micro`.
- Detail format visualisasi ASCII pada `inspect attn` dan `inspect history` agar rapi pada lebar terminal standar (80–100 kolom).

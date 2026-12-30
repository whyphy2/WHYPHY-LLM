# Desain Proyek 2: `WHYPHY-LLM v2` — Mini-LLM Kode 4 Bahasa (100% Buatan Sendiri, Nol Unduhan Publik)

**Tanggal:** 2026-12-30  
**Status:** Disetujui pengguna  
**Workspace / Repo:** `/Volumes/Storage/Research LLM` (`https://github.com/whyphy2/WHYPHY-LLM.git`)

---

## 1. Tujuan & Alasan (*Intent & Why*)

Proyek 2 mengembangkan `WHYPHY-LLM` menjadi **LLM khusus pemrograman yang 100% berdaulat dari hulu ke hilir**:
- **Nol bobot pihak ketiga** (100% dilatih dari inisialisasi bobot acak).
- **Nol unduhan dataset publik** (100% dataset dibuat, disintesis, dan diverifikasi secara lokal & offline di dalam proyek kita sendiri).
- **Fokus mendalam pada 4 bahasa utama:** **Python, JavaScript, TypeScript, dan SQL**, dengan percakapan & penjelasan **bilingual (Bahasa Indonesia + Bahasa Inggris)**.

Skala model dan dataset dirancang seimbang agar tidak *overfitting* dan tetap ringan dilatih di **Apple M2 16 GB** (~20 menit total untuk `code-tiny`) serta dapat dijalankan super ringan di CPU PC spek rendah lewat kuantisasi INT8 tulis sendiri (~2,3–5,1 MiB bobot).

---

## 2. Goals, Non-Goals, dan Anti-Goals

### Goals (Target Keberhasilan)
1. **100% Dataset Buatan Sendiri & Terverifikasi Offline (`self_code_data.py` + `self_code_textbook.py`):**
   - Menghasilkan korpus kode bersih ~3M–8M token (< 80 MiB disk) **tanpa koneksi internet** melalui 3 lapis:
     1. **Buku Teks Inti Tulisan Tangan:** ~120+ contoh kode idiomatik, pola algoritma, *data structures*, *debugging/bug-fix*, dan kueri SQL lintas **Python, JavaScript, TypeScript, SQL** beserta penjelasan natural **Bahasa Indonesia & Inggris**.
     2. **Compositional Code Synthesizer Terverifikasi:** 12 keluarga tugas algoritmik & praktis × 12 domain semantik dunia nyata (orders, grades, sensors, budget, inventory, logs, tasks, dll.) termasuk tugas **tulis fungsi**, **perbaiki bug**, **lacak output (*code tracing*)**, **kueri SQL**, dan **terjemahan lintas bahasa (Python ↔ JS/TS)**. Setiap sampel Python diverifikasi otomatis dengan `ast.parse()` + eksekusi uji hasil, sedangkan JS/TS/SQL diverifikasi struktur & delimiter-nya.
     3. **Slot Impor Kode Pribadi (`import-local-code`):** memungkinkan pengguna menambahkan kode/catatan miliknya sendiri dari folder proyek lokal ke korpus latihan kapan saja.
2. **Peningkatan Arsitektur & Tokenizer v2 (100% Backward-Compatible dengan Proyek 1):**
   - **Code-Aware Byte-Level BPE (`4.096` token)** dengan 3 special token **FIM** (`<|fim_prefix|>`, `<|fim_suffix|>`, `<|fim_middle|>`), pra-tokenisasi ramah kode (`[0-9]{1,3}`, indentasi, operator), dan pelatihan BPE cepat berbasis *lazy max-heap* (`heapq`).
   - **Konteks `768` token** (`code-tiny`) + **QK-Norm** (`RMSNorm(head_dim)` per-head-shared pada Q & K sebelum RoPE) pada preset **`code-nano` (~2,36M, ~2,3 MiB INT8)** dan **`code-tiny` (~5,21M, ~5,0 MiB INT8)**, plus **`code-micro` (~0,50M)** untuk tes instan.
   - **Pretraining dengan Fill-in-the-Middle (FIM 50% PSM)** + **Bilingual Code Chat SFT** (50% Indonesia / 50% Inggris, single-turn + 2-turn tulis→jelaskan/perbaiki, ditambah **10% FIM replay** agar satu checkpoint `sft_int8.pt` mahir chat bilingual **sekaligus** `complete-fim`!).
   - **Length-bucketed SFT batching** untuk memangkas padding berlebih dan mempercepat training di M2.
3. **Evaluator Kode Otomatis (`eval-code`):**
   - Mengukur *per-language validation perplexity* (4 bahasa), validitas sintaks & uji fungsi aman Python (`ast.parse` + subproses terisolasi), validitas struktur/delimiter lintas bahasa (sadar komentar & string), serta akurasi *Fill-in-the-Middle* (`fim_val`)—mendukung perbandingan adil `best.pt` vs `sft_best.pt` vs `sft_int8.pt`.
4. **Kompatibilitas Penuh Proyek 1:**
   - Seluruh **33 tes Proyek 1** dan checkpoint `runs/tiny/sft_int8.pt` tetap berjalan 100% tanpa perubahan.

### Non-Goals
- Tidak mengunduh korpus publik (Hugging Face / GitHub dump) maupun memakai bobot pretrained (Qwen/Llama/dll.).
- Tidak mengklaim menyaingi LLM coding skala miliaran parameter untuk debugging proyek besar harian (model ~5,2M dari korpus buatan sendiri difokuskan pada algoritma standar, utilitas fungsi, SQL dasar–menengah, debugging sederhana, dan eksperimen riset berdaulat).
- Tidak mencakup 8 bahasa tambahan lainnya pada iterasi ini (arsitektur generator modular sehingga bahasa tambahan bisa ditambah di iterasi berikutnya).
- Tidak membangun Web UI, IDE plugin, 3D modeling, atau pembuat gambar.

### Anti-Goals
- Merusak backward compatibility checkpoint/tokenizer Proyek 1 (`runs/tiny/sft_int8.pt`) atau konstanta modul v1 yang diimpor tes lama.
- Menghasilkan dataset template dangkal yang bocor antara *train* dan *validation* (validasi harus menahan kombinasi domain/parameter yang belum pernah dilihat saat training).
- Menyimpan sampel kode Python tidak valid secara sintaks ke dalam korpus latihan.
- Menambahkan dependensi Python eksternal baru (harus 0 paket tambahan di luar `.venv` Proyek 1).

---

## 3. Batasan & Lingkungan (*Constraints*)

| Aspek | Batasan | Sumber |
|---|---|---|
| Hardware utama | Apple M2, 16 GB Unified Memory, sisa disk ~33 GB di `/Volumes/Storage` | Cek hardware |
| Koneksi jaringan | **100% offline** saat pembuatan dataset, training, kuantisasi, chat, dan evaluasi | Keputusan pengguna ("nol unduhan publik") |
| Anggaran storage tambahan | `data/code/` < 100 MiB + `runs/code-tiny/` ~190 MiB → total tambahan **< 300 MiB** | Estimasi ukuran data & checkpoint |
| Anggaran waktu (Apple M2 MPS) | Generasi dataset < 25 dtk; Tokenizer 4K < 10 dtk; `code-tiny` pretrain (12M tok) ~10–14 mnt; SFT (2 epoch, bucketed) ~6–10 mnt → **~20–25 mnt total** | Kalibrasi dari benchmark nyata Proyek 1 (`18K–20K tok/s`) |
| Anggaran memori | Training `code-tiny` puncak RAM < 1,2 GiB; Inferensi INT8 bobot **~5,01 MiB** (`code-nano` **~2,28 MiB**), total RSS proses < 512 MiB di CPU | Target hemat memori |
| Dependensi | **0 paket baru** (tetap memakai `.venv` Proyek 1: `torch`, `numpy`, `pytest` + Python stdlib) | Reuse environment yang disetujui |

---

## 4. Pendekatan yang Dipertimbangkan (*Approaches*)

Kami mengevaluasi 3 pendekatan untuk `WHYPHY-LLM v2`:
1. **Pendekatan 1: Dense Modern + Code BPE 4K + FIM + QK-Norm + 100% Dataset Buatan Sendiri 4 Bahasa *(Dipilih)***
   - Memperluas langsung arsitektur `WHYPHY-LLM` yang sudah teruji dengan konteks 768, QK-Norm, FIM, dataset sintetis + buku teks terverifikasi eksekusi (bilingual ID/EN, 4 bahasa: Python, JS, TS, SQL), dan evaluator otomatis `eval-code`.
   - Dipilih karena paling stabil di M2, melatih 100% otak & data milik sendiri dalam ~20 menit, dan memaksimalkan kedalaman per bahasa pada ukuran otak 5,2M.
2. **Pendekatan 2: Dataset 100% Buatan Sendiri untuk Semua 12 Bahasa Sekaligus *(Ditolak)***
   - Variasi per bahasa jauh lebih dangkal dan kapasitas otak 5,2M terlalu terpecah sehingga rawan mencampur sintaks antar bahasa.
3. **Pendekatan 3: Mini-MoE (~40M total) atau Model Publik (Qwen Pruned/LoRA) *(Ditolak)***
   - Model publik bertentangan dengan keputusan pengguna ("100% otak & dataset sendiri"), sedangkan Mini-MoE terlalu besar dan rawan *overfitting* untuk korpus buatan sendiri ~3–8M token.

---

## 5. Arsitektur & Keputusan Desain

### 5.1 Ringkasan Keputusan Pengguna
- **Kedaulatan penuh:** 100% otak dari bobot acak + 100% dataset buatan kita sendiri (**nol unduhan publik**).
- **Cakupan bahasa:** 4 bahasa inti mendalam — **Python, JavaScript, TypeScript, SQL**.
- **Target hardware & antarmuka:** Fokus Apple M2 16 GB (tetap jalan di CPU PC biasa via INT8), CLI terminal + mode inspeksi.
- **Pendekatan:** Pendekatan 1 (Dense Modern + Code BPE + FIM + QK-Norm + Evaluator Kode).

### 5.2 Pilihan Desain & Kontrak Teknis *(Usulan / Pilihan Kami)*

#### a) Backward-Compatible `BPETokenizer` v2 & Heap Acceleration (`tokenizer.py`)
- Konstanta modul v1 (`SPECIAL_TOKENS`, `BYTE_OFFSET = 7`, `MERGE_OFFSET = 263`) **tetap dipertahankan tidak berubah** agar tidak mematahkan impor tes Proyek 1.
- Semua method `BPETokenizer` memakai atribut per-instance: `self.special_tokens`, `self.byte_offset`, `self.merge_offset`, `self.pretoken_mode` (`"v1"` atau `"code"`), `self._pretoken_pattern`, dan `self._special_split_pattern`.
- **Skema token mode `"code"`:**
  - `0..6`: 7 special token inti **identik ID-nya** dengan v1 (`PAD=0, BOS=1, EOS=2, SYSTEM=3, USER=4, ASSISTANT=5, EOT=6`).
  - `7..9`: 3 special token FIM: `7:<|fim_prefix|>`, `8:<|fim_suffix|>`, `9:<|fim_middle|>`.
  - `10..265`: 256 raw UTF-8 bytes (`byte_offset = 10`).
  - `266..vocab_size-1`: learned BPE merges (`merge_offset = 266`, validasi `vocab_size > self.merge_offset`).
- **Code-Aware pre-tokenizer (stdlib `re`, lossless 100% UTF-8):**
  `r" ?[A-Za-z_]+| ?[0-9]{1,3}| ?[^\sA-Za-z0-9_]+|\n+|[^\S\n]+"`
- **Kompatibilitas & Proteksi FIM:**
  - `from_dict()` menyetel default `pretoken_mode = "v1"` jika key tidak ada (kompatibel 100% dengan `runs/tiny/sft_int8.pt`).
  - Properti `has_fim_tokens` + `fim_ids`; perintah `complete-fim`, setiap pengkodean sampel FIM (baik pretraining `--fim-rate > 0` maupun FIM replay di SFT) wajib melempar `ValueError` jika diberi tokenizer v1 (mencegah tabrakan ID `7` yang merupakan byte `0x00` di v1), dan `eval-code` otomatis melewati sub-tes FIM dengan catatan jelas bila checkpoint memakai tokenizer v1.
- **Percepatan Training BPE (`heapq`):** Mengganti pemindaian linear `pair_counts` dengan *lazy max-heap* menggunakan kunci `(-count, a, b)` (mendorong ulang pasangan yang berubah naik maupun turun ke heap, lalu mengabaikan entri basi saat pop) agar determinisme 100% identik namun training 4.096–8.192 token selesai dalam beberapa detik.

#### b) Preset Model `code-*` & QK-Norm (`config.py`, `model.py`, `quantize.py`)
- `ModelConfig` menambah field opsional `qk_norm: bool = False` (default `False` pada `from_dict()` demi kompatibilitas penuh checkpoint v1) dan memperbarui `expected_param_count()` agar menambahkan `2 * head_dim` per layer ketika `qk_norm=True`.
- Saat `qk_norm=True`, `CausalGroupedQueryAttention` memasang `self.q_norm = RMSNorm(head_dim)` dan `self.k_norm = RMSNorm(head_dim)` (berbagi parameter antar head, diterapkan pada tensor `(B, heads, T, head_dim)` **sebelum** `apply_rope`). Saat `qk_norm=False`, keduanya `None` sehingga key `state_dict` v1 tidak berubah sama sekali.
- `quantize_model_int8()` dan `create_empty_quantized_model()` menyalin bobot `q_norm` & `k_norm` dalam `float32` ketika `config.qk_norm=True`. `LoadedCheckpoint` / `save_checkpoint` / `load_checkpoint` menambahkan field primitif opsional `system_prompt: str | None = None` (tetap `CHECKPOINT_FORMAT_VERSION = 1`, aman `weights_only=True`, kompatibel v1 lewat `.get("system_prompt")`) yang diteruskan otomatis oleh `run_sft` (termasuk `--resume`) dan `mini-llm quantize`.

Semua ukuran di tabel menggunakan **MiB / KiB** biner (konsisten dengan `inspect_tools.py`):

| Preset | `vocab` | `d_model` | `layers` | `heads / kv` | `d_ff` | `max_seq` | `qk_norm` | Parameter Eksak | Bobot FP32 | Bobot INT8 | KV-Cache (FP16 / FP32) | Budget Pretrain | Estimasi M2 |
|---|---:|---:|---:|---|---:|---:|:---:|---:|---:|---:|---|---|---|
| `code-micro` | 1.024 | 128 | 2 | 4 / 2 | 352 | 256 | Ya | **500.480** | 1,91 MiB | 0,49 MiB | 128 KiB / 256 KiB | 100K tok | < 10 dtk (CPU) |
| `code-nano` | 4.096 | 192 | 4 | 6 / 2 (3x) | 512 | 512 | Ya | **2.361.280** | 9,01 MiB | **2,28 MiB** | 0,50 MiB / 1,00 MiB | 6M tok | ~4–5 mnt |
| `code-tiny` | 4.096 | 256 | 6 | 8 / 2 (4x) | 688 | 768 | Ya | **5.205.632** | 19,86 MiB | **5,01 MiB** | 1,13 MiB / 2,25 MiB | **12M tok** | ~10–14 mnt |

- **Hyperparameter Training Default:**
  - `code-micro`: `micro_batch=4, grad_accum=1, seq_len=128, lr=1e-3`; SFT `epochs=2, micro_batch=4, grad_accum=1, lr=3e-4`.
  - `code-nano`: `micro_batch=8, grad_accum=2, seq_len=512 (8.192 tok/step → 732 step), lr=1e-3`; SFT `epochs=2, micro_batch=8, grad_accum=2, lr=2e-4`.
  - `code-tiny`: `micro_batch=4, grad_accum=4, seq_len=768 (12.288 tok/step → 976 step), lr=8e-4`; SFT `epochs=2, micro_batch=4, grad_accum=4, lr=1.5e-4, dropout=0.05`.

#### c) Generator Dataset 100% Buatan Sendiri (`self_code_textbook.py`, `self_code_data.py`)
Seluruh data disimpan terpisah di `data/code/` (tidak menyentuh `data/` Proyek 1):
1. **Lapis 1 — Buku Teks Inti (`self_code_textbook.py`):**
   - ~120+ modul referensi idiomatik tulisan tangan lintas **Python, JavaScript, TypeScript, SQL** (algoritma klasik, struktur data, validasi/parsing, *error handling*, OOP/interface, kueri SQL JOIN/GROUP BY/CTE/window, serta studi kasus bug-fix), masing-masing disertai komentar & penjelasan **Bahasa Indonesia dan Inggris**.
2. **Lapis 2 — Compositional Code Synthesizer Terverifikasi (`self_code_data.py`):**
   - **12 keluarga tugas** (transformasi numerik, filter/agregasi koleksi, manipulasi string/parsing, manipulasi dict/object, pencarian/sorting/interval, operasi grid/matriks, kelas/interface stateful, rekursi/DP, **debugging/bug-fix**, **code tracing dengan output hasil eksekusi nyata**, **kueri SQL relasional**, dan **terjemahan lintas bahasa Python ↔ JS/TS**) × **12 domain semantik** (orders, grades, sensors, budget, inventory, logs, books, movies, tasks, recipes, workouts, game scores).
   - **Gerbang verifikasi otomatis saat generasi:**
     - Setiap sampel Python **wajib** lulus `ast.parse()` dan (untuk fungsi murni/tracing) eksekusi uji kebenaran sebelum ditulis ke korpus—sampel gagal dibuang otomatis.
     - Setiap sampel JS/TS/SQL lulus pengecek keseimbangan delimiter & kata kunci bahasa.
   - **Pemisahan Anti-Kebocoran (`domain-level holdout` + deduplikasi SHA-256):**
     - Dari 12 domain semantik, **10 domain** khusus masuk ke split `train`, sedangkan **2 domain** (`recipes`, `workouts`) ditahan penuh khusus ke split `val` (`pretrain_val`, `sft_val`, `fim_val`)! Dengan begitu validasi **benar-benar menguji generalisasi ke domain/nama variabel yang belum pernah dilihat saat training**.
   - **Target volume default (`build-self-code-data`):**
     - `pretrain_train.jsonl`: ~16.000 dokumen kode & dokumentasi terverifikasi (~4.000/bahasa ≈ ~3,5M–5M token unik).
     - `pretrain_val.jsonl`: ~1.200 dokumen held-out (300/bahasa dari domain terpisah).
     - `fim_val.jsonl`: ~200 sampel FIM held-out (50/bahasa, raw `{language, prefix, suffix, middle}`).
     - `sft_train.jsonl`: ~12.000 percakapan bilingual (**~50% Bahasa Indonesia, ~50% Bahasa Inggris**): ~65% single-turn (tulis/perbaiki/lacak/terjemahkan kode), ~25% **2-turn** (tulis kode → jelaskan cara kerja / tambahkan penanganan *edge case*), dan **~10% FIM replay** agar `sft_int8.pt` tetap kuat di `complete-fim`!
     - `sft_val.jsonl`: ~800 percakapan held-out dari domain terpisah.
3. **Lapis 3 — Impor Kode Pribadi (`import-local-code`):**
   - Membaca file `.py`, `.js`, `.ts`, `.sql` dari folder pilihan pengguna (mengabaikan `.git`, `.venv`, `node_modules`, file > 64 KB, dan pola rahasia seperti `.env`), otomatis menambahkan header native bahasa di baris 0, memvalidasi `.py` lewat `ast.parse()`, menduplikasi-saring lewat SHA-256 agar idempoten saat dijalankan berulang, lalu menulis ke `data/code/raw/custom_pretrain.jsonl`. Juga mendukung flag opsional `--sft-file <path>` untuk menggabungkan contoh chat pribadi ke `data/code/raw/custom_sft.jsonl`.
   - `train-tokenizer` dan `tokenize-code-data` otomatis menggabungkan `custom_pretrain.jsonl` & `custom_sft.jsonl` jika file tersebut ada di `data/code/raw/`.
4. **Header Bahasa, Skema Diskriminator SFT, & Transformasi FIM (`tokenize-code-data`):**
   - Setiap dokumen pretraining menggunakan komentar native bahasa masing-masing di baris 0 (`# Language: python`, `// Language: javascript`, `// Language: typescript`, `-- Language: sql`) agar valid secara sintaks di tiap bahasa!
   - **FIM 50% (PSM):** hanya diterapkan pada dokumen dengan `total_tokens <= max_seq_len` dan `>= 4` baris kode setelah baris header; baris 0 (header bahasa) selalu dikunci di dalam `prefix`! Format: `<|bos|><|fim_prefix|>{prefix}<|fim_suffix|>{suffix}<|fim_middle|>{middle}<|eos|>`. Dokumen yang melebihi `max_seq_len` tetap dikodekan LTR standar (`<|bos|>{doc}<|eos|>`).
   - **Skema Diskriminator `sft_train.jsonl` (Heterogen Chat + FIM Replay):**
     - Baris chat: `{"type": "chat", "turns": [[user, asst], ...]}` (baris lama tanpa `"type"` yang memiliki `"turns"`, termasuk `custom_sft.jsonl`, otomatis dianggap `"chat"`).
     - Baris FIM replay (~10%): `{"type": "fim", "language": "...", "prefix": "...", "suffix": "...", "middle": "..."}`, dikodekan sebagai `<|bos|><|fim_prefix|>{prefix}<|fim_suffix|>{suffix}<|fim_middle|>{middle}<|eos|>` dengan `loss_mask = 1` hanya pada `{middle}<|eos|>`.
   - **SFT Metadata, Filter Panjang Aman, & Length-Bucketed Batching:**
     - `sft_train.pt` / `sft_val.pt` menyimpan field `"system_prompt"` (`"You are WHYPHY-LLM, a compact coding assistant for Python, JavaScript, TypeScript, and SQL."`) agar diteruskan otomatis ke checkpoint SFT & INT8.
     - Karena `code-nano` (`max_seq_len=512`) dan `code-tiny` (`max_seq_len=768`) berbagi `processed_v4096/`, `run_sft` dan `inspect_tools._compute_validation_perplexity` secara otomatis menyaring contoh SFT dengan `len(ids) - 1 > model.config.max_seq_len` (sambil mencetak peringatan jumlah yang dilewati) sehingga `code-nano` tidak pernah crash.
     - **Length-bucketed batching deterministik (`train.py`):** tiap epoch membentuk `micro_batches: list[list[int]]` terurut berdasarkan panjang contoh (memadatkan micro-batch sisa terakhir di dalam bucket-nya agar batas epoch tidak bergeser), lalu mengacak urutan micro-batch dengan `random.Random(seed)` dan mendukung `--resume` deterministik lewat `batch_cursor = start_step * sft_cfg.grad_accum_steps`.

#### d) Adaptasi System Prompt, `generate_fim()`, & CLI (`generate.py`, `cli.py`)
- **System prompt adaptif (perbaikan bug v1):** `chat --system` default menjadi `None` dan diselesaikan berurutan: flag `--system` eksplisit → metadata `system_prompt` di checkpoint → `DEFAULT_CODE_SYSTEM_PROMPT` bila `tokenizer.pretoken_mode == "code"` → `DEFAULT_SYSTEM_PROMPT` (v1).
- **`generate_fim()` aman terhadap pemotongan konteks:** jika `len(prompt_ids) + reserve > max_seq_len`, memotong bagian awal `prefix` dan/atau bagian akhir `suffix` secara seimbang sambil **selalu mempertahankan** `[BOS, FIM_PREFIX, ..., FIM_SUFFIX, ..., FIM_MIDDLE]`. Berhenti pada `(EOS_ID, EOT_ID, FIM_PREFIX_ID, FIM_SUFFIX_ID, FIM_MIDDLE_ID)`.
- `--preset` di `cli.py` memakai `sorted(MODEL_PRESETS)` secara dinamis; preset `code-*` otomatis mencari default `runs/tokenizer_code_v{vocab}.json`.
- Subperintah baru & diperbarui:
  ```text
  mini-llm build-self-code-data [--data-dir data/code] [--seed 42] [--n-pretrain 16000] [--n-sft 12000]
  mini-llm import-local-code    --source <dir> [--sft-file <jsonl>] [--data-dir data/code]
  mini-llm train-tokenizer      --data-dir data/code --vocab-size 4096 --mode code --out runs/tokenizer_code_v4096.json
  mini-llm tokenize-code-data   [--data-dir data/code] [--tokenizer runs/tokenizer_code_v4096.json] [--max-seq-len 768] [--fim-rate 0.5]
  mini-llm pretrain             --preset code-tiny --data-dir data/code
  mini-llm sft                  --checkpoint runs/code-tiny/best.pt --data-dir data/code
  mini-llm quantize             --checkpoint runs/code-tiny/sft_best.pt --out runs/code-tiny/sft_int8.pt --val-data data/code/processed_v4096/sft_val.pt
  mini-llm complete-fim         --checkpoint runs/code-tiny/sft_int8.pt --prefix "# Language: python\ndef add(a, b):\n    " --suffix "\nprint(add(2, 3))"
  mini-llm eval-code            --checkpoint runs/code-tiny/sft_int8.pt [--val-file data/code/raw/pretrain_val.jsonl] [--fim-file data/code/raw/fim_val.jsonl] [--device cpu]
  mini-llm chat                 --checkpoint runs/code-tiny/sft_int8.pt --inspect
  ```

#### e) Evaluator Kode Otomatis & Keamanan Sandbox (`eval_code.py`)
1. **Per-Language Validation Perplexity (4 Bahasa):** Menghitung *token-weighted NLL* (`exp(sum(nll)/sum(tok))`) terpisah untuk `python`, `javascript`, `typescript`, dan `sql` pada `pretrain_val.jsonl` (mendukung *chunking* bila dokumen > `max_seq_len`, default `--max-val-per-lang 80` agar selesai ~10–15 dtk di CPU).
2. **Uji Generasi Sintaks & Fungsi (24 prompt deterministik = 6/bahasa: 3 Inggris + 3 Bahasa Indonesia):**
   - Setiap item memiliki **dua prompt** (`base_prefix` untuk `stage=="pretrain"` dan `chat_prompt` untuk `stage=="sft"`, dipilih otomatis oleh `loaded.stage` atau `--prompt-mode auto|base|chat`) agar perbandingan Base vs SFT vs INT8 adil.
   - **Ekstraksi kode sesuai mode:** pada mode `chat`, mengekstrak blok kode dari pagar markdown ```` ```lang ... ``` ```` (fallback ke baris kode jika tanpa pagar); pada mode `base`, menggabungkan `base_prefix + generated` sebelum validasi sintaks/lexer.
   - **Python (`ast.parse` + Uji Eksekusi Sandbox Ketat):**
     - Cek sintaks `ast.parse()`.
     - Uji fungsional mengekstrak hanya `ast.FunctionDef` target (tanpa decorator) dan menerapkan **AST node allowlist ketat** (menolak `Import`, `ImportFrom`, `ClassDef`, `Global`, `Nonlocal`, `GeneratorExp`, `Yield`, `YieldFrom`, `AsyncFunctionDef`, `Await`, `LShift`, `Pow` eksponen besar), **allowlist eksplisit nama atribut/method aman** pada `ast.Attribute` (memblokir semua atribut `_`-prefixed, `gi_*`, `f_*`, `cr_*`, `ag_*`, `tb_*`, `format`, `format_map`), lalu dijalankan pada `subprocess.run([sys.executable, "-I", ...], timeout=2.0)` dengan `__builtins__` minimal (termasuk `safe_range` berbatas panjang) dan `RLIMIT_CPU`.
   - **Lexer Delimiter Per-Bahasa (Sadar Komentar & String):**
     - **Python:** komentar `#`, string `'...'`, `"..."`, `'''...'''`, `"""..."""` dengan escape `\`.
     - **JavaScript / TypeScript:** komentar `//` dan `/* */` saja (**bukan** `--` atau `#`, agar `i--` tidak salah dibaca sebagai komentar!), string `'...'`, `"..."`, `` `...` `` dengan escape `\`.
     - **SQL:** komentar `--` dan `/* */`, string `'...'` dengan escape `''` (gaya standar SQL), identifier `"..."`.
     - Mengecek keseimbangan `()`, `{}`, `[]`, kutip utuh, dan kata kunci target bahasa setelah komentar & string diabaikan.
3. **Uji FIM (`fim_val.jsonl`):** mengevaluasi sampel *Fill-in-the-Middle* held-out (default 40 sampel = 10/bahasa): *line-prefix match*, keseimbangan struktur kode hasil sambungan, dan `ast.parse()` untuk hasil sambungan Python!

### 5.3 Struktur Perubahan di Repo `WHYPHY-LLM`
```text
src/mini_llm/
  config.py              # (Edit) Tambah qk_norm, preset code-micro / code-nano / code-tiny
  tokenizer.py           # (Edit) Per-instance special_tokens & pretoken_mode ("v1"|"code"), heapq BPE, guard FIM
  model.py               # (Edit) Dukungan opsional QK-Norm (RMSNorm(head_dim) sebelum RoPE)
  quantize.py            # (Edit) Salin bobot QK-Norm float32 & propagasi metadata system_prompt saat INT8
  train.py               # (Edit) Length-bucketed SFT batching deterministik, filter max_seq_len, & propagasi system_prompt
  self_code_textbook.py  # (Baru) ~120+ contoh buku teks idiomatik tulisan tangan (4 bahasa, ID+EN)
  self_code_data.py      # (Baru) Compositional synthesizer terverifikasi (12 keluarga × 12 domain), domain holdout, FIM transform, local importer
  eval_code.py           # (Baru) Per-language perplexity, AST-hardened Python sandbox, lexer delimiter JS/TS/SQL, uji FIM
  generate.py            # (Edit) Tambah `generate_fim()` aman pemotongan konteks + adaptif system prompt
  cli.py                 # (Edit) Tambah build-self-code-data, import-local-code, tokenize-code-data, complete-fim, eval-code
tests/
  test_code_v2.py        # (Baru) Tes backward compatibility v1, Code BPE+heap+FIM guard, QK-Norm+INT8, domain-holdout zero leakage, sandbox security, & E2E code-micro
```

---

## 6. Yang Diserahkan ke Tahap Perencanaan & Implementasi (*Left to the Builder*)

- Rincian isi 12 keluarga tugas di `self_code_data.py` dan ~120 contoh buku teks di `self_code_textbook.py` agar variasinya kaya, idiomatik, dan lulus 100% verifikasi sintaks/eksekusi.
- Kalibrasi akhir jumlah variasi per keluarga tugas agar ukuran total `pretrain_train` (~16K dokumen ≈ ~3,5–5M token) dan `sft_train` (~12K contoh) dihasilkan dalam < 25 detik offline.
- Daftar rinci 24 prompt evaluasi (6 per bahasa: 3 EN + 3 ID) di `eval_code.py`.
- Pembaruan `README.md` agar mendokumentasikan Proyek 1 (`TinyStories`) dan Proyek 2 (`WHYPHY-LLM v2 — 100% Self-Made 4-Language Code Edition`) secara berdampingan.

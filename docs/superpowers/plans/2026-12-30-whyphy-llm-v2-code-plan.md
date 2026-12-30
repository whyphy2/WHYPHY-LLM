# Rencana Implementasi Proyek 2: `WHYPHY-LLM v2` — Mini-LLM Kode 4 Bahasa (100% Buatan Sendiri)

**Tanggal:** 2026-12-30  
**Referensi Desain:** [2026-12-30-whyphy-llm-v2-code-design.md](../specs/2026-12-30-whyphy-llm-v2-code-design.md)  
**Environment:** `.venv` Proyek 1 (0 paket baru, 100% offline)

---

## Urutan Eksekusi Bertahap (TDD + Backward Compatibility Penuh)

### Task 1: Preset `code-*` & `qk_norm` (`config.py`)
- Tambah `qk_norm: bool = False` pada `ModelConfig`, perbarui `expected_param_count()` (`+ 2 * head_dim` per layer saat `qk_norm=True`), `from_dict()` (default `False`), serta preset `code-micro` (500.480), `code-nano` (2.361.280), dan `code-tiny` (5.205.632) beserta `TrainConfig` & `SFTConfig`.

### Task 2: Code-Aware BPE Tokenizer v2 & Percepatan `heapq` (`tokenizer.py`)
- Pertahankan konstanta modul v1 (`SPECIAL_TOKENS`, `BYTE_OFFSET=7`, `MERGE_OFFSET=263`).
- Tambah `CODE_SPECIAL_TOKENS` (10 token termasuk `<|fim_prefix|>=7`, `<|fim_suffix|>=8`, `<|fim_middle|>=9`), `CODE_PRETOKEN_PATTERN`, atribut per-instance (`special_tokens`, `byte_offset`, `merge_offset`, `pretoken_mode`, `has_fim_tokens`), kompatibilitas `from_dict()` v1, dan ganti pemindaian linear dengan *lazy max-heap* `heapq` `(-count, a, b)`.

### Task 3: QK-Norm, Propagasi `system_prompt` INT8, & `generate_fim()` (`model.py`, `quantize.py`, `generate.py`)
- `model.py`: tambah `q_norm` & `k_norm` (`RMSNorm(head_dim)` sebelum `apply_rope` saat `qk_norm=True`, `None` saat `False` agar `state_dict` v1 identik).
- `quantize.py`: salin bobot `q_norm`/`k_norm` dalam `float32`, tambah metadata primitif opsional `system_prompt: str | None = None` pada `LoadedCheckpoint`/`save_checkpoint`/`load_checkpoint`.
- `generate.py`: tambah `DEFAULT_CODE_SYSTEM_PROMPT`, helper `resolve_system_prompt()`, dan `generate_fim()` (pemotongan konteks aman mempertahankan `[BOS, FIM_PREFIX, ..., FIM_SUFFIX, ..., FIM_MIDDLE]`, stop pada `(EOS, EOT, FIM_*)`).

### Task 4: Length-Bucketed SFT Batching & Filter Panjang (`data.py`, `train.py`, `inspect_tools.py`)
- `data.py`: simpan/baca `"system_prompt"` opsional pada `SFTDataset` (kompatibel v1).
- `train.py`: tambah *length-bucketed micro-batching* deterministik per epoch + `--resume` lewat `batch_cursor`, saring otomatis contoh SFT `> model.config.max_seq_len` (aman berbagi `processed_v4096` antara `code-nano` dan `code-tiny`), dan propagasi `system_prompt` ke checkpoint SFT.
- `inspect_tools.py`: saring contoh SFT `> max_seq_len` pada `_compute_validation_perplexity` dan sesuaikan prompt benchmark speed bila `pretoken_mode == "code"`.

### Task 5: Buku Teks Kode Tulisan Tangan Bilingual (`self_code_textbook.py`)
- Tulis ~120+ contoh kode idiomatik lintas Python, JavaScript, TypeScript, dan SQL lengkap dengan penjelasan natural Bahasa Indonesia & Inggris, bug-fix, serta pola Q&A 2-turn.

### Task 6: Compositional Code Synthesizer Terverifikasi & Impor Lokal (`self_code_data.py`)
- Bangun 12 keluarga tugas × 12 domain semantik (10 domain train, 2 domain `recipes` & `workouts` ditahan khusus untuk validasi + deduplikasi SHA-256).
- Verifikasi Python otomatis via `ast.parse()` + uji eksekusi; validasi struktur/delimiter JS/TS/SQL; header komentar native bahasa di baris 0; diskriminator JSONL `{"type": "chat"}` vs `{"type": "fim"}` (10% FIM replay di SFT); transformasi FIM 50% PSM (mengunci baris 0 di `prefix`, melewati dokumen `> max_seq_len`); serta `import_local_code()` + auto-merge `custom_pretrain.jsonl` / `custom_sft.jsonl`.

### Task 7: Evaluator Kode Otomatis, CLI, & Suite Tes v2 (`eval_code.py`, `cli.py`, `README.md`, `tests/test_code_v2.py`)
- `eval_code.py`: per-language token-weighted perplexity (4 bahasa), 24 prompt evaluasi dual-mode (`base_prefix` vs `chat_prompt`, 3 EN + 3 ID per bahasa), sandbox eksekusi Python ketat (AST node & attribute allowlist + `subprocess -I` + `safe_range` + timeout 2s), lexer delimiter per-bahasa (JS/TS `//`, `/* */` tanpa merusak `i--`; SQL `--`, `/* */`, `''`), dan uji FIM.
- `cli.py`: tambah `build-self-code-data`, `import-local-code`, `tokenize-code-data`, `complete-fim`, `eval-code`, flag `--mode` di `train-tokenizer`, `--preset` dinamis `sorted(MODEL_PRESETS)`, resolusi tokenizer `code-*`, dan `--system` adaptif di `chat`.
- Verifikasi: seluruh 33 tes Proyek 1 + seluruh tes baru `tests/test_code_v2.py` lulus 100%, serta verifikasi muat checkpoint `runs/tiny/sft_int8.pt`.

### Task 8: Generasi Dataset 100% Offline, Training `code-tiny` (~5,21M), INT8, & Evaluasi Nyata di M2
- Jalankan `build-self-code-data` → `train-tokenizer --mode code` → `tokenize-code-data` → `pretrain --preset code-tiny` (~10–14 mnt M2 MPS) → `sft` (~6–10 mnt M2 MPS) → `quantize` (FP32 vs INT8) → `eval-code` (bandingkan `best.pt` vs `sft_best.pt` vs `sft_int8.pt`) → uji chat bilingual ID/EN + `complete-fim`!

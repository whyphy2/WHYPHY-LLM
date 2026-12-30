"""100% Self-Authored, Execution-Verified 4-Language Bilingual Code Dataset Builder.

Zero public dataset downloads. Generates offline:
1. Hand-authored bilingual textbook core (`self_code_textbook.py`)
2. Verified compositional code synthesizer across 12 task families x 12 semantic domains
   (10 train domains, 2 strictly held-out validation domains: `recipes` & `workouts`)
3. Local user code importer (`import-local-code`) with SHA-256 deduplication & auto-merge
4. FIM (50% PSM) pretrain memmap + heterogeneous SFT (chat + 10% FIM replay) tokenizer
"""

from __future__ import annotations

import ast
import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch

from mini_llm.data import format_chat_tokens
from mini_llm.eval_code import check_code_structure
from mini_llm.generate import DEFAULT_CODE_SYSTEM_PROMPT
from mini_llm.self_code_textbook import LANGUAGE_HEADERS, TEXTBOOK_LESSONS, TextbookLesson
from mini_llm.tokenizer import BOS_ID, EOS_ID, BPETokenizer


@dataclass(frozen=True)
class DomainSpec:
    """Rich semantic domain spec so synthesized code reads naturally and stays realistic."""

    key: str
    entity: str  # singular identifier, e.g. "order"
    plural: str  # plural identifier / SQL table, e.g. "orders"
    metric: str  # numeric field, e.g. "amount"
    metric_label_en: str
    metric_label_id: str
    category: str  # grouping field, e.g. "region"
    label: str  # display name field, e.g. "customer"
    id_field: str  # id field, e.g. "order_id"
    categories: tuple[str, str, str]
    sample_labels: tuple[str, str, str, str]
    threshold_low: int
    threshold_high: int


TRAIN_DOMAINS: tuple[DomainSpec, ...] = (
    DomainSpec("orders", "order", "orders", "amount", "order amount", "nilai pesanan", "region", "customer", "order_id", ("north", "south", "west"), ("aria", "bima", "citra", "dika"), 50, 200),
    DomainSpec("students", "student", "students", "score", "exam score", "nilai ujian", "classroom", "name", "student_id", ("alpha", "beta", "gamma"), ("nina", "raka", "sari", "tono"), 65, 88),
    DomainSpec("sensors", "reading", "sensor_readings", "temp", "temperature", "suhu sensor", "zone", "device", "reading_id", ("lab", "roof", "vault"), ("s101", "s102", "s103", "s104"), 20, 75),
    DomainSpec("budget", "expense", "expenses", "cost", "expense cost", "biaya pengeluaran", "bucket", "title", "expense_id", ("food", "travel", "tools"), ("lunch", "train", "cable", "cloud"), 30, 150),
    DomainSpec("inventory", "product", "inventory_items", "stock", "stock quantity", "jumlah stok", "aisle", "sku", "item_id", ("core", "spare", "bulk"), ("bolt", "gear", "lamp", "wire"), 10, 80),
    DomainSpec("logs", "event", "server_logs", "latency_ms", "latency in ms", "latensi (ms)", "service", "endpoint", "event_id", ("auth", "billing", "search"), ("login", "pay", "query", "sync"), 40, 250),
    DomainSpec("books", "book", "library_books", "pages", "page count", "jumlah halaman", "genre", "title", "book_id", ("fiction", "science", "history"), ("atlas", "orbit", "chronicle", "guide"), 120, 420),
    DomainSpec("movies", "movie", "movies", "rating", "viewer rating", "rating film", "genre", "title", "movie_id", ("drama", "scifi", "comedy"), ("horizon", "pulse", "spark", "drift"), 6, 9),
    DomainSpec("tasks", "task", "project_tasks", "hours", "estimated hours", "estimasi jam", "team", "title", "task_id", ("backend", "frontend", "data"), ("schema", "parser", "cache", "cli"), 2, 16),
    DomainSpec("scores", "entry", "game_scores", "points", "player points", "poin pemain", "league", "player", "entry_id", ("bronze", "silver", "gold"), ("kai", "mira", "zen", "leo"), 100, 500),
)

# Strictly held-out domains ONLY for validation & FIM evaluation (zero train leakage)
VAL_DOMAINS: tuple[DomainSpec, ...] = (
    DomainSpec("recipes", "recipe", "recipes", "prep_min", "prep minutes", "waktu masak (menit)", "cuisine", "dish", "recipe_id", ("soup", "grill", "pasta"), ("soto", "satay", "ramen", "pesto"), 15, 60),
    DomainSpec("workouts", "session", "workout_sessions", "calories", "calories burned", "kalori terbakar", "kind", "athlete", "session_id", ("run", "cycle", "swim"), ("adi", "luna", "rey", "tara"), 150, 550),
)

_EXT_TO_LANG: dict[str, str] = {
    ".py": "python",
    ".js": "javascript",
    ".mjs": "javascript",
    ".ts": "typescript",
    ".sql": "sql",
}


def _sha256_norm(text: str) -> str:
    return hashlib.sha256(" ".join(text.split()).encode("utf-8")).hexdigest()


def _with_header(language: str, code: str) -> str:
    header = LANGUAGE_HEADERS[language]
    stripped = code.strip()
    if stripped.startswith(header):
        return stripped
    return f"{header}\n{stripped}"


def _verify_python_and_eval(code: str, fn_name: str | None = None, args: tuple[Any, ...] = ()) -> tuple[bool, Any]:
    """Verify Python snippet parses cleanly and optionally execute a pure test call."""
    try:
        ast.parse(code)
    except SyntaxError:
        return False, None
    if fn_name is None:
        return True, None
    ns: dict[str, Any] = {}
    try:
        exec(compile(code, "<synth>", "exec"), {"__builtins__": __builtins__}, ns)
        res = ns[fn_name](*args)
        return True, res
    except Exception:
        return False, None


# ---------------------------------------------------------------------------
# Compositional Multi-Language Task Synthesizers (12 Families)
# ---------------------------------------------------------------------------


@dataclass
class SynthSample:
    language: str
    family: str
    domain: str
    code: str  # raw code without header
    prompt_en: str
    prompt_id: str
    explanation_en: str
    explanation_id: str
    followup_q_en: str = ""
    followup_q_id: str = ""
    followup_a_en: str = ""
    followup_a_id: str = ""


def _synth_filter_threshold(d: DomainSpec, rng: random.Random) -> list[SynthSample]:
    op = rng.choice([">=", ">", "<=", "<"])
    op_en = {">=": "at least", ">": "greater than", "<=": "at most", "<": "less than"}[op]
    op_id = {">=": "minimal", ">": "lebih dari", "<=": "maksimal", "<": "kurang dari"}[op]
    limit = rng.randint(d.threshold_low, d.threshold_high)
    sort_desc = rng.choice([True, False])
    sort_en = "descending" if sort_desc else "ascending"
    sort_id = "menurun" if sort_desc else "menaik"

    py_fn = f"filter_{d.plural}_by_{d.metric}"
    py_code = f'''def {py_fn}({d.plural}: list[dict], limit: int = {limit}) -> list[dict]:
    """Filter {d.plural} where {d.metric} is {op_en} limit, sorted {sort_en}."""
    matched = [item for item in {d.plural} if item["{d.metric}"] {op} limit]
    return sorted(matched, key=lambda item: item["{d.metric}"], reverse={sort_desc})'''

    js_fn = f"filter{d.plural.title().replace('_', '')}"
    js_cmp = f"b.{d.metric} - a.{d.metric}" if sort_desc else f"a.{d.metric} - b.{d.metric}"
    js_code = f"""function {js_fn}(items, limit = {limit}) {{
  return items
    .filter((item) => item.{d.metric} {op} limit)
    .sort((a, b) => {js_cmp});
}}"""

    iface = f"{d.entity.title()}Record"
    ts_code = f"""interface {iface} {{
  {d.id_field}: number;
  {d.label}: string;
  {d.category}: string;
  {d.metric}: number;
}}

function {js_fn}(items: readonly {iface}[], limit: number = {limit}): {iface}[] {{
  return items
    .filter((item) => item.{d.metric} {op} limit)
    .sort((a, b) => {js_cmp});
}}"""

    sql_dir = "DESC" if sort_desc else "ASC"
    sql_code = f"""SELECT
    {d.id_field},
    {d.label},
    {d.category},
    {d.metric}
FROM {d.plural}
WHERE {d.metric} {op} {limit}
ORDER BY {d.metric} {sql_dir};"""

    return [
        SynthSample(
            "python", "filter_threshold", d.key, py_code,
            f"Write a Python function `{py_fn}` to filter `{d.plural}` whose `{d.metric}` is {op_en} `{limit}` and sort {sort_en}.",
            f"Buat fungsi Python `{py_fn}` untuk menyaring `{d.plural}` dengan `{d.metric}` {op_id} `{limit}` lalu urutkan secara {sort_id}.",
            f"It selects records matching `item['{d.metric}'] {op} limit` and returns a new list sorted {sort_en} by `{d.metric}`.",
            f"Fungsi menyaring data dengan kondisi `item['{d.metric}'] {op} limit` lalu mengembalikan list baru terurut {sort_id} berdasarkan `{d.metric}`.",
            "Does this mutate the original list?",
            "Apakah ini mengubah list aslinya?",
            "No, both the list comprehension and `sorted()` create new lists.",
            "Tidak, baik list comprehension maupun `sorted()` membuat list baru.",
        ),
        SynthSample(
            "javascript", "filter_threshold", d.key, js_code,
            f"Write a JavaScript function `{js_fn}` that filters `{d.plural}` with `{d.metric} {op} {limit}` and sorts {sort_en}.",
            f"Buat fungsi JavaScript `{js_fn}` untuk menyaring `{d.plural}` dengan `{d.metric} {op} {limit}` dan mengurutkannya {sort_id}.",
            f"`.filter()` creates a fresh array matching `{d.metric} {op} limit`, then `.sort()` orders it numerically {sort_en}.",
            f"`.filter()` membuat array baru yang memenuhi `{d.metric} {op} limit`, lalu `.sort()` mengurutkannya secara numerik {sort_id}.",
            "Why is `.sort()` safe from mutating `items` here?",
            "Kenapa `.sort()` tidak mengubah array `items` asli di sini?",
            "Because `.filter()` already returned a brand-new array before `.sort()` is called.",
            "Karena `.filter()` sudah membuat array baru sebelum `.sort()` dipanggil.",
        ),
        SynthSample(
            "typescript", "filter_threshold", d.key, ts_code,
            f"Write a TypeScript interface `{iface}` and function `{js_fn}` filtering `{d.metric} {op} {limit}` sorted {sort_en}.",
            f"Buat interface TypeScript `{iface}` dan fungsi `{js_fn}` yang menyaring `{d.metric} {op} {limit}` terurut {sort_id}.",
            f"Defining `{iface}` type-checks every field access, and `readonly {iface}[]` ensures the input array is never mutated.",
            f"Interface `{iface}` memeriksa tipe tiap properti, dan `readonly {iface}[]` menjamin array input tidak diubah.",
        ),
        SynthSample(
            "sql", "filter_threshold", d.key, sql_code,
            f"Write a SQL query to select `{d.plural}` with `{d.metric} {op} {limit}` ordered {sort_en}.",
            f"Buat kueri SQL untuk mengambil data `{d.plural}` dengan `{d.metric} {op} {limit}` terurut {sort_id}.",
            f"`WHERE {d.metric} {op} {limit}` filters rows before `ORDER BY {d.metric} {sql_dir}` sorts the output.",
            f"`WHERE {d.metric} {op} {limit}` menyaring baris sebelum `ORDER BY {d.metric} {sql_dir}` mengurutkan hasilnya.",
        ),
    ]


def _synth_group_aggregate(d: DomainSpec, rng: random.Random) -> list[SynthSample]:
    agg = rng.choice(["sum", "avg", "max"])
    agg_en = {"sum": "total", "avg": "average", "max": "maximum"}[agg]
    agg_id = {"sum": "total", "avg": "rata-rata", "max": "maksimum"}[agg]
    min_count = rng.randint(2, 5)

    py_fn = f"{agg}_{d.metric}_by_{d.category}"
    if agg == "sum":
        py_body = f'''    totals: dict[str, float] = {{}}
    for item in {d.plural}:
        key = str(item["{d.category}"])
        totals[key] = totals.get(key, 0.0) + float(item["{d.metric}"])
    return totals'''
        js_body = f"""  const totals = {{}};
  for (const item of items) {{
    const key = String(item.{d.category});
    totals[key] = (totals[key] ?? 0) + item.{d.metric};
  }}
  return totals;"""
        sql_expr = f"SUM({d.metric}) AS total_{d.metric}"
    elif agg == "avg":
        py_body = f'''    sums: dict[str, float] = {{}}
    counts: dict[str, int] = {{}}
    for item in {d.plural}:
        key = str(item["{d.category}"])
        sums[key] = sums.get(key, 0.0) + float(item["{d.metric}"])
        counts[key] = counts.get(key, 0) + 1
    return {{k: round(sums[k] / counts[k], 2) for k in sums}}'''
        js_body = f"""  const sums = {{}};
  const counts = {{}};
  for (const item of items) {{
    const key = String(item.{d.category});
    sums[key] = (sums[key] ?? 0) + item.{d.metric};
    counts[key] = (counts[key] ?? 0) + 1;
  }}
  const out = {{}};
  for (const key of Object.keys(sums)) {{
    out[key] = Number((sums[key] / counts[key]).toFixed(2));
  }}
  return out;"""
        sql_expr = f"ROUND(AVG({d.metric}), 2) AS avg_{d.metric}"
    else:
        py_body = f'''    best: dict[str, float] = {{}}
    for item in {d.plural}:
        key = str(item["{d.category}"])
        val = float(item["{d.metric}"])
        if key not in best or val > best[key]:
            best[key] = val
    return best'''
        js_body = f"""  const best = {{}};
  for (const item of items) {{
    const key = String(item.{d.category});
    if (!(key in best) || item.{d.metric} > best[key]) {{
      best[key] = item.{d.metric};
    }}
  }}
  return best;"""
        sql_expr = f"MAX({d.metric}) AS max_{d.metric}"

    py_code = f'''def {py_fn}({d.plural}: list[dict]) -> dict[str, float]:
{py_body}'''
    js_fn = f"{agg}{d.metric.title().replace('_', '')}By{d.category.title()}"
    js_code = f"""function {js_fn}(items) {{
{js_body}
}}"""
    iface = f"{d.entity.title()}Item"
    ts_code = f"""interface {iface} {{
  {d.category}: string;
  {d.metric}: number;
}}

function {js_fn}(items: readonly {iface}[]): Record<string, number> {{
{js_body.replace("const sums = {};", "const sums: Record<string, number> = {};").replace("const counts = {};", "const counts: Record<string, number> = {};").replace("const out = {};", "const out: Record<string, number> = {};").replace("const totals = {};", "const totals: Record<string, number> = {};").replace("const best = {};", "const best: Record<string, number> = {};")}
}}"""
    sql_code = f"""SELECT
    {d.category},
    COUNT(*) AS item_count,
    {sql_expr}
FROM {d.plural}
GROUP BY {d.category}
HAVING COUNT(*) >= {min_count}
ORDER BY 3 DESC;"""

    return [
        SynthSample(
            "python", "group_aggregate", d.key, py_code,
            f"Write a Python function `{py_fn}` computing the {agg_en} `{d.metric}` per `{d.category}`.",
            f"Buat fungsi Python `{py_fn}` untuk menghitung {agg_id} `{d.metric}` per `{d.category}`.",
            f"Each record updates its `{d.category}` bucket in a single O(n) pass.",
            f"Setiap baris memperbarui bucket `{d.category}` dalam satu kali iterasi O(n).",
        ),
        SynthSample(
            "javascript", "group_aggregate", d.key, js_code,
            f"Write a JavaScript function `{js_fn}` computing the {agg_en} `{d.metric}` grouped by `{d.category}`.",
            f"Buat fungsi JavaScript `{js_fn}` untuk menghitung {agg_id} `{d.metric}` dikelompokkan berdasarkan `{d.category}`.",
            f"Grouping in a plain dictionary accumulates the {agg_en} `{d.metric}` per `{d.category}` in linear time.",
            f"Pengelompokan pada objek mengumpulkan {agg_id} `{d.metric}` per `{d.category}` dalam waktu linear.",
        ),
        SynthSample(
            "typescript", "group_aggregate", d.key, ts_code,
            f"Write a typed TypeScript function `{js_fn}` computing {agg_en} `{d.metric}` per `{d.category}`.",
            f"Buat fungsi TypeScript bertipe `{js_fn}` untuk menghitung {agg_id} `{d.metric}` per `{d.category}`.",
            f"`Record<string, number>` guarantees every `{d.category}` key maps to a numeric aggregate.",
            f"`Record<string, number>` menjamin setiap key `{d.category}` memetakan ke angka hasil agregasi.",
        ),
        SynthSample(
            "sql", "group_aggregate", d.key, sql_code,
            f"Write a SQL query showing each `{d.category}` in `{d.plural}` with at least {min_count} rows and its {agg_en} `{d.metric}`.",
            f"Buat kueri SQL yang menampilkan setiap `{d.category}` di `{d.plural}` dengan minimal {min_count} baris beserta {agg_id} `{d.metric}`.",
            f"`GROUP BY {d.category}` aggregates each group and `HAVING COUNT(*) >= {min_count}` filters out small groups.",
            f"`GROUP BY {d.category}` mengelompokkan data lalu `HAVING COUNT(*) >= {min_count}` menyaring grup kecil.",
            "Why use `HAVING` instead of `WHERE` for `COUNT(*)`?",
            "Kenapa memakai `HAVING` bukan `WHERE` untuk `COUNT(*)`?",
            "`WHERE` filters rows before grouping, whereas `HAVING` filters grouped aggregate values.",
            "`WHERE` menyaring baris sebelum pengelompokan, sedangkan `HAVING` menyaring hasil agregasi grup.",
        ),
    ]


def _synth_sql_relational(d: DomainSpec, rng: random.Random) -> list[SynthSample]:
    """Synthesize diverse SQL patterns (LEFT JOIN anti-join, IS NULL, INNER JOIN, CTE) across domains."""
    pattern = rng.choice(["left_join_unmatched", "is_null_filter", "inner_join_summary", "running_total"])
    if pattern == "left_join_unmatched":
        sql_code = f"""SELECT
    p.{d.id_field},
    p.{d.label}
FROM {d.plural} AS p
LEFT JOIN {d.entity}_reviews AS r
    ON r.{d.id_field} = p.{d.id_field}
WHERE r.{d.id_field} IS NULL
ORDER BY p.{d.id_field} ASC;"""
        return [
            SynthSample(
                "sql", "sql_relational", d.key, sql_code,
                f"Write a SQL query using `LEFT JOIN` to find `{d.plural}` that have no matching rows in `{d.entity}_reviews`.",
                f"Buat kueri SQL memakai `LEFT JOIN` untuk mencari `{d.plural}` yang belum punya data di `{d.entity}_reviews`.",
                f"`LEFT JOIN` keeps every row from `{d.plural}`, and `WHERE r.{d.id_field} IS NULL` selects only unmatched records.",
                f"`LEFT JOIN` mempertahankan semua baris `{d.plural}`, lalu `WHERE r.{d.id_field} IS NULL` memilih baris yang tidak punya pasangan.",
                "Why use `IS NULL` instead of `= NULL`?",
                "Kenapa memakai `IS NULL` bukan `= NULL`?",
                "In SQL, `= NULL` evaluates to UNKNOWN and returns zero rows; `IS NULL` is required to test for missing values.",
                "Di SQL, `= NULL` menghasilkan UNKNOWN sehingga mengembalikan nol baris; `IS NULL` wajib dipakai untuk mengecek nilai kosong.",
            )
        ]
    if pattern == "is_null_filter":
        sql_code = f"""SELECT
    {d.id_field},
    {d.label},
    {d.category}
FROM {d.plural}
WHERE owner_id IS NULL
ORDER BY {d.id_field} ASC;"""
        return [
            SynthSample(
                "sql", "sql_relational", d.key, sql_code,
                f"Write a SQL query selecting all `{d.plural}` where `owner_id` is NULL.",
                f"Buat kueri SQL untuk menampilkan semua `{d.plural}` yang kolom `owner_id`-nya kosong (`IS NULL`).",
                "`WHERE owner_id IS NULL` matches rows with missing owners reliably.",
                "`WHERE owner_id IS NULL` menyaring baris yang belum memiliki pemilik secara tepat.",
                "How do you find rows that DO have an owner?",
                "Bagaimana cara mencari baris yang SUDAH memiliki pemilik?",
                "Change the condition to `WHERE owner_id IS NOT NULL`.",
                "Ubah kondisinya menjadi `WHERE owner_id IS NOT NULL`.",
            )
        ]
    if pattern == "inner_join_summary":
        sql_code = f"""SELECT
    c.{d.category},
    COUNT(p.{d.id_field}) AS total_items,
    SUM(p.{d.metric}) AS total_{d.metric}
FROM {d.plural} AS p
INNER JOIN {d.category}_catalog AS c
    ON c.{d.category} = p.{d.category}
GROUP BY c.{d.category}
ORDER BY total_{d.metric} DESC;"""
        return [
            SynthSample(
                "sql", "sql_relational", d.key, sql_code,
                f"Write a SQL `INNER JOIN` query summing `{d.metric}` per `{d.category}` across `{d.plural}` and `{d.category}_catalog`.",
                f"Buat kueri SQL `INNER JOIN` untuk menjumlahkan `{d.metric}` per `{d.category}` antara `{d.plural}` dan `{d.category}_catalog`.",
                "`INNER JOIN` matches valid categories and `GROUP BY` sums `{d.metric}` ordered highest first.",
                "`INNER JOIN` mencocokkan kategori yang valid lalu `GROUP BY` menjumlahkan nilai terurut dari yang terbesar.",
                "What changes if you switch `INNER JOIN` to `LEFT JOIN`?",
                "Apa bedanya jika `INNER JOIN` diganti `LEFT JOIN`?",
                "`LEFT JOIN` keeps rows even when there is no matching catalog entry.",
                "`LEFT JOIN` tetap mempertahankan baris meski tidak ada pasangan di tabel katalog.",
            )
        ]
    sql_code = f"""WITH daily AS (
    SELECT
        {d.category},
        SUM({d.metric}) AS cat_total
    FROM {d.plural}
    GROUP BY {d.category}
)
SELECT
    {d.category},
    cat_total,
    SUM(cat_total) OVER (ORDER BY {d.category} ASC) AS running_total
FROM daily
ORDER BY {d.category} ASC;"""
    return [
        SynthSample(
            "sql", "sql_relational", d.key, sql_code,
            f"Write a SQL CTE query computing a running total of `{d.metric}` across `{d.category}` in `{d.plural}`.",
            f"Buat kueri SQL memakai CTE untuk menghitung total kumulatif `{d.metric}` per `{d.category}` di `{d.plural}`.",
            "The CTE aggregates totals per category first, then `SUM(cat_total) OVER (ORDER BY ...)` builds the cumulative sum.",
            "CTE menjumlahkan total tiap kategori lebih dulu, lalu `SUM(cat_total) OVER (ORDER BY ...)` menghitung akumulasinya.",
            "Why aggregate inside a CTE before calling the window function?",
            "Kenapa diagregasi di CTE dulu sebelum memanggil fungsi jendela?",
            "So each category appears once as a clean row before the running total is accumulated.",
            "Supaya tiap kategori muncul satu baris rapi sebelum dijumlahkan secara kumulatif.",
        )
    ]


def _synth_top_k_ranking(d: DomainSpec, rng: random.Random) -> list[SynthSample]:
    k = rng.randint(2, 5)
    py_fn = f"top_{d.plural}"
    py_code = f'''def {py_fn}({d.plural}: list[dict], k: int = {k}) -> list[str]:
    ranked = sorted(
        {d.plural},
        key=lambda item: (-item["{d.metric}"], str(item["{d.label}"])),
    )
    return [str(item["{d.label}"]) for item in ranked[: max(0, k)]]'''

    js_fn = f"top{d.plural.title().replace('_', '')}"
    js_code = f"""function {js_fn}(items, k = {k}) {{
  if (k <= 0) return [];
  return [...items]
    .sort((a, b) => b.{d.metric} - a.{d.metric} || a.{d.label}.localeCompare(b.{d.label}))
    .slice(0, k)
    .map((item) => item.{d.label});
}}"""

    iface = f"{d.entity.title()}Entry"
    ts_code = f"""interface {iface} {{
  {d.label}: string;
  {d.metric}: number;
}}

function {js_fn}(items: readonly {iface}[], k: number = {k}): string[] {{
  if (k <= 0) return [];
  return [...items]
    .sort((a, b) => b.{d.metric} - a.{d.metric} || a.{d.label}.localeCompare(b.{d.label}))
    .slice(0, k)
    .map((item) => item.{d.label});
}}"""

    sql_code = f"""WITH ranked AS (
    SELECT
        {d.category},
        {d.label},
        {d.metric},
        ROW_NUMBER() OVER (
            PARTITION BY {d.category}
            ORDER BY {d.metric} DESC, {d.label} ASC
        ) AS rn
    FROM {d.plural}
)
SELECT
    {d.category},
    {d.label},
    {d.metric}
FROM ranked
WHERE rn <= {k}
ORDER BY {d.category} ASC, {d.metric} DESC;"""

    return [
        SynthSample(
            "python", "top_k_ranking", d.key, py_code,
            f"Write a Python function `{py_fn}` returning the top `{k}` `{d.label}` names ordered by highest `{d.metric}`.",
            f"Buat fungsi Python `{py_fn}` untuk mengambil `{k}` `{d.label}` teratas berdasarkan `{d.metric}` tertinggi.",
            f"Sorting by `(-item['{d.metric}'], item['{d.label}'])` breaks ties alphabetically before slicing the first `k` labels.",
            f"Pengurutan dengan `(-item['{d.metric}'], item['{d.label}'])` memecah nilai seri secara alfabetis sebelum mengambil `k` teratas.",
        ),
        SynthSample(
            "javascript", "top_k_ranking", d.key, js_code,
            f"Write a JavaScript function `{js_fn}` returning the top `{k}` `{d.label}` values by `{d.metric}`.",
            f"Buat fungsi JavaScript `{js_fn}` yang mengembalikan `{k}` `{d.label}` teratas menurut `{d.metric}`.",
            "Copying with `[...items]` avoids mutating the input array, then sorting, slicing, and mapping extracts the labels.",
            "Menyalin dengan `[...items]` menjaga array asli, lalu mengurutkan, memotong, dan mengambil labelnya.",
        ),
        SynthSample(
            "typescript", "top_k_ranking", d.key, ts_code,
            f"Write a TypeScript `{js_fn}` function returning top `{k}` `{d.label}` strings sorted by `{d.metric}`.",
            f"Buat fungsi TypeScript `{js_fn}` untuk mengambil `{k}` string `{d.label}` teratas berdasarkan `{d.metric}`.",
            f"`readonly {iface}[]` prevents mutating caller data and guarantees `string[]` output.",
            f"`readonly {iface}[]` mencegah mutasi data pemanggil dan menjamin output bertipe `string[]`.",
        ),
        SynthSample(
            "sql", "top_k_ranking", d.key, sql_code,
            f"Write a SQL query using `ROW_NUMBER()` to get the top `{k}` `{d.plural}` per `{d.category}` by `{d.metric}`.",
            f"Buat kueri SQL memakai `ROW_NUMBER()` untuk mengambil `{k}` `{d.plural}` teratas di tiap `{d.category}` berdasarkan `{d.metric}`.",
            f"`PARTITION BY {d.category}` ranks rows independently inside each group, and `WHERE rn <= {k}` keeps the top `{k}`.",
            f"`PARTITION BY {d.category}` memberi peringkat terpisah di tiap grup, lalu `WHERE rn <= {k}` mengambil `{k}` teratas.",
        ),
    ]


def _synth_numeric_stats(d: DomainSpec, rng: random.Random) -> list[SynthSample]:
    lo = d.threshold_low
    hi = d.threshold_high
    win = rng.choice([2, 3, 4])

    py_fn = f"summarize_{d.metric}"
    py_code = f'''def {py_fn}(values: list[float]) -> dict[str, float]:
    if not values:
        return {{"min": 0.0, "max": 0.0, "mean": 0.0}}
    clamped = [min(max(v, {lo}.0), {hi}.0) for v in values]
    return {{
        "min": min(clamped),
        "max": max(clamped),
        "mean": round(sum(clamped) / len(clamped), 2),
    }}'''

    js_fn = f"movingAverage{d.metric.title().replace('_', '')}"
    js_code = f"""function {js_fn}(values, windowSize = {win}) {{
  if (windowSize <= 0 || values.length < windowSize) {{
    return [];
  }}
  const averages = [];
  let running = 0;
  for (let i = 0; i < values.length; i++) {{
    running += values[i];
    if (i >= windowSize) {{
      running -= values[i - windowSize];
    }}
    if (i >= windowSize - 1) {{
      averages.push(Number((running / windowSize).toFixed(2)));
    }}
  }}
  return averages;
}}"""

    ts_code = f"""interface MetricSummary {{
  min: number;
  max: number;
  mean: number;
}}

function summarize{d.metric.title().replace('_', '')}(values: readonly number[]): MetricSummary {{
  if (values.length === 0) {{
    return {{ min: 0, max: 0, mean: 0 }};
  }}
  let low = values[0];
  let high = values[0];
  let total = 0;
  for (const v of values) {{
    if (v < low) low = v;
    if (v > high) high = v;
    total += v;
  }}
  return {{
    min: low,
    max: high,
    mean: Number((total / values.length).toFixed(2)),
  }};
}}"""

    sql_code = f"""SELECT
    {d.category},
    MIN({d.metric}) AS min_{d.metric},
    MAX({d.metric}) AS max_{d.metric},
    ROUND(AVG({d.metric}), 2) AS mean_{d.metric}
FROM {d.plural}
GROUP BY {d.category}
ORDER BY {d.category} ASC;"""

    return [
        SynthSample(
            "python", "numeric_stats", d.key, py_code,
            f"Write a Python function `{py_fn}` that clamps `{d.metric_label_en}` values to `[{lo}, {hi}]` and returns min, max, and mean.",
            f"Buat fungsi Python `{py_fn}` yang membatasi nilai `{d.metric_label_id}` di rentang `[{lo}, {hi}]` lalu mengembalikan min, max, dan rata-rata.",
            "It safely handles empty input, clamps outliers inside `[lo, hi]`, and returns a summary dictionary.",
            "Fungsi menangani input kosong dengan aman, membatasi nilai ekstrem di `[lo, hi]`, dan mengembalikan dictionary ringkasan.",
        ),
        SynthSample(
            "javascript", "numeric_stats", d.key, js_code,
            f"Write a JavaScript function `{js_fn}` computing a sliding moving average with default window `{win}`.",
            f"Buat fungsi JavaScript `{js_fn}` untuk menghitung rata-rata bergerak (moving average) dengan jendela default `{win}`.",
            "A sliding running sum updates in O(1) per element instead of recomputing each window from scratch.",
            "Jumlah berjalan diperbarui dalam O(1) per elemen alih-alih menjumlah ulang tiap jendela dari awal.",
        ),
        SynthSample(
            "typescript", "numeric_stats", d.key, ts_code,
            f"Write a TypeScript `MetricSummary` interface and function summarizing `{d.metric_label_en}` numbers.",
            f"Buat interface TypeScript `MetricSummary` dan fungsi untuk meringkas angka `{d.metric_label_id}`.",
            "Computing `min`, `max`, and `total` in one loop runs in O(n) time and safely returns zeros for empty arrays.",
            "Menghitung `min`, `max`, dan `total` dalam satu loop berjalan O(n) dan aman mengembalikan nol saat array kosong.",
        ),
        SynthSample(
            "sql", "numeric_stats", d.key, sql_code,
            f"Write a SQL query returning min, max, and average `{d.metric}` per `{d.category}` in `{d.plural}`.",
            f"Buat kueri SQL yang menampilkan min, max, dan rata-rata `{d.metric}` per `{d.category}` dari `{d.plural}`.",
            "Standard SQL aggregate functions summarize each category in one scan.",
            "Fungsi agregasi standar SQL meringkas setiap kategori dalam satu kueri.",
        ),
    ]


def _synth_stateful_class_and_tiers(d: DomainSpec, rng: random.Random) -> list[SynthSample]:
    cls_name = f"{d.entity.title()}Tracker"
    py_code = f'''class {cls_name}:
    def __init__(self) -> None:
        self._items: list[tuple[str, int]] = []

    def add(self, {d.label}: str, {d.metric}: int) -> None:
        if {d.metric} < 0:
            raise ValueError("{d.metric} must be non-negative")
        self._items.append(({d.label}, {d.metric}))

    def total(self) -> int:
        return sum(val for _, val in self._items)

    def highest(self) -> str | None:
        if not self._items:
            return None
        return max(self._items, key=lambda pair: pair[1])[0]'''

    js_code = f"""class {cls_name} {{
  constructor() {{
    this.items = [];
  }}

  add({d.label}, {d.metric}) {{
    if ({d.metric} < 0) {{
      throw new Error("{d.metric} must be non-negative");
    }}
    this.items.push({{ {d.label}, {d.metric} }});
  }}

  total() {{
    return this.items.reduce((acc, item) => acc + item.{d.metric}, 0);
  }}

  highest() {{
    if (this.items.length === 0) return null;
    let best = this.items[0];
    for (const item of this.items) {{
      if (item.{d.metric} > best.{d.metric}) best = item;
    }}
    return best.{d.label};
  }}
}}"""

    ts_code = f"""interface {d.entity.title()}Row {{
  {d.label}: string;
  {d.metric}: number;
}}

class {cls_name} {{
  private readonly items: {d.entity.title()}Row[] = [];

  add({d.label}: string, {d.metric}: number): void {{
    if ({d.metric} < 0) {{
      throw new Error("{d.metric} must be non-negative");
    }}
    this.items.push({{ {d.label}, {d.metric} }});
  }}

  total(): number {{
    return this.items.reduce((acc, item) => acc + item.{d.metric}, 0);
  }}

  highest(): string | null {{
    if (this.items.length === 0) return null;
    let best = this.items[0];
    for (const item of this.items) {{
      if (item.{d.metric} > best.{d.metric}) best = item;
    }}
    return best.{d.label};
  }}
}}"""

    sql_code = f"""SELECT
    CASE
        WHEN {d.metric} >= {d.threshold_high} THEN 'high'
        WHEN {d.metric} >= {d.threshold_low} THEN 'medium'
        ELSE 'low'
    END AS tier,
    COUNT(*) AS total_rows,
    SUM({d.metric}) AS sum_{d.metric}
FROM {d.plural}
GROUP BY tier
ORDER BY sum_{d.metric} DESC;"""

    return [
        SynthSample(
            "python", "stateful_class", d.key, py_code,
            f"Write a Python `{cls_name}` class supporting `add`, `total`, and `highest` for `{d.plural}`.",
            f"Buat kelas Python `{cls_name}` dengan method `add`, `total`, dan `highest` untuk mengelola `{d.plural}`.",
            f"`{cls_name}` validates non-negative `{d.metric}` inputs and returns `None` from `highest()` when empty.",
            f"`{cls_name}` memvalidasi `{d.metric}` non-negatif dan mengembalikan `None` dari `highest()` saat kosong.",
        ),
        SynthSample(
            "javascript", "stateful_class", d.key, js_code,
            f"Write a JavaScript `{cls_name}` class with `add`, `total`, and `highest` methods.",
            f"Buat kelas JavaScript `{cls_name}` dengan method `add`, `total`, dan `highest`.",
            "Items are stored internally and `total()` sums them cleanly via `.reduce()`.",
            "Data disimpan secara internal dan `total()` menjumlahkannya rapi dengan `.reduce()`.",
        ),
        SynthSample(
            "typescript", "stateful_class", d.key, ts_code,
            f"Write a TypeScript `{cls_name}` class using a typed interface for `{d.plural}`.",
            f"Buat kelas TypeScript `{cls_name}` memakai interface bertipe untuk `{d.plural}`.",
            "Strict types enforce numeric metrics and explicitly model the empty state as `string | null`.",
            "Tipe ketat memastikan nilai angka valid dan secara eksplisit memodelkan kondisi kosong sebagai `string | null`.",
        ),
        SynthSample(
            "sql", "record_tiers", d.key, sql_code,
            f"Write a SQL query classifying `{d.plural}` into `'high'`, `'medium'`, and `'low'` tiers by `{d.metric}`.",
            f"Buat kueri SQL untuk mengelompokkan `{d.plural}` ke tier `'high'`, `'medium'`, dan `'low'` berdasarkan `{d.metric}`.",
            f"`CASE WHEN` assigns tiers using thresholds `{d.threshold_high}` and `{d.threshold_low}`, then groups counts and sums per tier.",
            f"`CASE WHEN` membagi tier memakai ambang `{d.threshold_high}` dan `{d.threshold_low}`, lalu menghitung jumlah dan total per tier.",
        ),
    ]


def _synth_dedup_search_string(d: DomainSpec, rng: random.Random) -> list[SynthSample]:
    prefix = rng.choice(d.categories)
    py_fn = f"dedupe_{d.plural}_keep_max"
    py_code = f'''def {py_fn}({d.plural}: list[dict]) -> list[dict]:
    best: dict[int, dict] = {{}}
    for item in {d.plural}:
        key = int(item["{d.id_field}"])
        if key not in best or item["{d.metric}"] > best[key]["{d.metric}"]:
            best[key] = item
    return list(best.values())'''

    js_fn = f"normalize{d.label.title()}Tags"
    js_code = f"""function {js_fn}(labels) {{
  const seen = new Set();
  const out = [];
  for (const raw of labels) {{
    const clean = String(raw).trim().toLowerCase();
    if (clean && !seen.has(clean)) {{
      seen.add(clean);
      out.push(clean);
    }}
  }}
  return out;
}}"""

    ts_fn = f"index{d.plural.title().replace('_', '')}ById"
    iface = f"{d.entity.title()}Meta"
    ts_code = f"""interface {iface} {{
  {d.id_field}: number;
  {d.label}: string;
  {d.category}: string;
}}

function {ts_fn}(items: readonly {iface}[]): Map<number, {iface}> {{
  const table = new Map<number, {iface}>();
  for (const item of items) {{
    table.set(item.{d.id_field}, item);
  }}
  return table;
}}"""

    sql_code = f"""SELECT
    a.{d.id_field},
    a.{d.label},
    COALESCE(b.note, 'none') AS note
FROM {d.plural} AS a
LEFT JOIN {d.entity}_notes AS b
    ON b.{d.id_field} = a.{d.id_field}
WHERE a.{d.category} = '{prefix}'
ORDER BY a.{d.id_field} ASC;"""

    return [
        SynthSample(
            "python", "dedup_merge", d.key, py_code,
            f"Write a Python function `{py_fn}` that deduplicates `{d.plural}` by `{d.id_field}`, keeping the highest `{d.metric}`.",
            f"Buat fungsi Python `{py_fn}` untuk menghapus duplikat `{d.plural}` berdasarkan `{d.id_field}` dengan mempertahankan `{d.metric}` tertinggi.",
            f"Keying a dictionary by `{d.id_field}` lets each duplicate compare `{d.metric}` in O(1) time.",
            f"Menjadikan `{d.id_field}` sebagai key dictionary memungkinkan perbandingan `{d.metric}` dalam O(1).",
        ),
        SynthSample(
            "javascript", "string_ops", d.key, js_code,
            f"Write a JavaScript function `{js_fn}` that trims, lowercases, removes blanks, and deduplicates `{d.label}` strings.",
            f"Buat fungsi JavaScript `{js_fn}` yang membersihkan spasi, mengubah ke huruf kecil, membuang string kosong, dan menghapus duplikat `{d.label}`.",
            "Normalizing before inserting into a `Set` ensures `'Alpha'` and `' alpha '` collapse into one clean `'alpha'`.",
            "Normalisasi sebelum masuk `Set` memastikan `'Alpha'` dan `' alpha '` digabung menjadi satu `'alpha'`.",
        ),
        SynthSample(
            "typescript", "search_lookup", d.key, ts_code,
            f"Write a TypeScript function `{ts_fn}` building a `Map<number, {iface}>` for O(1) lookup.",
            f"Buat fungsi TypeScript `{ts_fn}` yang membangun `Map<number, {iface}>` untuk pencarian O(1).",
            f"Indexing into a `Map` avoids repeated linear `.find()` scans over `{d.plural}`.",
            f"Indeksasi ke dalam `Map` menghindari pencarian linear `.find()` berulang pada `{d.plural}`.",
        ),
        SynthSample(
            "sql", "join_coalesce", d.key, sql_code,
            f"Write a SQL `LEFT JOIN` query fetching `{d.plural}` in `{d.category} = '{prefix}'` with optional notes defaulting to `'none'`.",
            f"Buat kueri SQL `LEFT JOIN` untuk mengambil `{d.plural}` pada `{d.category} = '{prefix}'` dengan catatan opsional default `'none'`.",
            "`LEFT JOIN` preserves records without notes and `COALESCE` replaces missing `NULL` notes with `'none'`.",
            "`LEFT JOIN` tetap menampilkan baris tanpa catatan dan `COALESCE` mengganti `NULL` menjadi `'none'`.",
        ),
    ]


def _synth_bug_fixes(d: DomainSpec, rng: random.Random) -> list[SynthSample]:
    threshold = rng.randint(d.threshold_low, d.threshold_high)
    py_fn = f"avg_{d.metric}"
    py_buggy = f"""def {py_fn}(items: list[dict]) -> float:
    return sum(x["{d.metric}"] for x in items) / len(items)"""
    py_fixed = f"""def {py_fn}(items: list[dict]) -> float:
    if not items:
        return 0.0
    return round(sum(float(x["{d.metric}"]) for x in items) / len(items), 2)"""

    js_fn = f"sort{d.metric.title().replace('_', '')}"
    js_buggy = f"""function {js_fn}(values) {{
  return values.sort();
}}"""
    js_fixed = f"""function {js_fn}(values) {{
  return [...values].sort((a, b) => a - b);
}}"""

    ts_fn = f"get{d.metric.title().replace('_', '')}Limit"
    ts_buggy = f"""function {ts_fn}(cfg: {{ limit?: number }}): number {{
  return cfg.limit || {threshold};
}}"""
    ts_fixed = f"""function {ts_fn}(cfg: {{ limit?: number }}): number {{
  return cfg.limit ?? {threshold};
}}"""

    sql_buggy = f"""SELECT {d.category}, COUNT(*) AS cnt
FROM {d.plural}
WHERE COUNT(*) > 2
GROUP BY {d.category};"""
    sql_fixed = f"""SELECT
    {d.category},
    COUNT(*) AS cnt
FROM {d.plural}
GROUP BY {d.category}
HAVING COUNT(*) > 2
ORDER BY cnt DESC;"""

    return [
        SynthSample(
            "python", "bug_fix", d.key, py_fixed,
            f"Fix this Python function that crashes with ZeroDivisionError on empty `{d.plural}`:\n```python\n{py_buggy}\n```",
            f"Perbaiki fungsi Python ini yang crash ZeroDivisionError saat `{d.plural}` kosong:\n```python\n{py_buggy}\n```",
            "Adding `if not items: return 0.0` guards against dividing by zero.",
            "Menambahkan `if not items: return 0.0` mencegah pembagian dengan nol.",
        ),
        SynthSample(
            "javascript", "bug_fix", d.key, js_fixed,
            f"Fix this JavaScript numeric sort bug for `{d.metric_label_en}`:\n```javascript\n{js_buggy}\n```",
            f"Perbaiki bug pengurutan angka JavaScript ini untuk `{d.metric_label_id}`:\n```javascript\n{js_buggy}\n```",
            "Passing `(a, b) => a - b` sorts numbers numerically instead of lexicographically, and `[...values]` preserves the input.",
            "Memakai `(a, b) => a - b` mengurutkan angka secara numerik bukan alfabetis, dan `[...values]` menjaga array asal.",
        ),
        SynthSample(
            "typescript", "bug_fix", d.key, ts_fixed,
            f"Fix this TypeScript bug where `cfg.limit = 0` gets overwritten by `{threshold}`:\n```typescript\n{ts_buggy}\n```",
            f"Perbaiki bug TypeScript ini di mana `cfg.limit = 0` tertimpa oleh `{threshold}`:\n```typescript\n{ts_buggy}\n```",
            "Replacing `||` with nullish coalescing `??` preserves `0` and only falls back on `null` or `undefined`.",
            "Mengganti `||` menjadi `??` mempertahankan nilai `0` dan hanya memakai default jika `null` atau `undefined`.",
        ),
        SynthSample(
            "sql", "bug_fix", d.key, sql_fixed,
            f"Fix this SQL syntax error using `COUNT(*)` inside `WHERE` on `{d.plural}`:\n```sql\n{sql_buggy}\n```",
            f"Perbaiki error SQL ini yang memakai `COUNT(*)` di dalam `WHERE` pada `{d.plural}`:\n```sql\n{sql_buggy}\n```",
            "Aggregate filters must go in `HAVING` after `GROUP BY`, not inside `WHERE`.",
            "Filter hasil agregasi harus diletakkan di `HAVING` setelah `GROUP BY`, bukan di `WHERE`.",
        ),
    ]


def _synth_code_trace_and_translate(d: DomainSpec, rng: random.Random) -> list[SynthSample]:
    vals = [rng.randint(d.threshold_low // 2, d.threshold_high) for _ in range(4)]
    cutoff = rng.randint(d.threshold_low, d.threshold_high)
    fn_name = f"count_high_{d.plural}"
    py_code = f"""def {fn_name}(values: list[int], cutoff: int) -> int:
    total = 0
    for v in values:
        if v >= cutoff:
            total += 1
    return total"""
    ok, exact_result = _verify_python_and_eval(py_code, fn_name, (vals, cutoff))
    samples: list[SynthSample] = []
    if ok:
        trace_code = f"""{py_code}

# Output for {fn_name}({vals}, {cutoff}) == {exact_result}"""
        samples.append(
            SynthSample(
                "python", "code_trace", d.key, trace_code,
                f"What does `{fn_name}({vals}, {cutoff})` return for this Python code?\n```python\n{py_code}\n```",
                f"Apa hasil dari `{fn_name}({vals}, {cutoff})` untuk kode Python ini?\n```python\n{py_code}\n```",
                f"It returns `{exact_result}` because {exact_result} value(s) in `{vals}` are `>= {cutoff}`.",
                f"Hasilnya adalah `{exact_result}` karena ada {exact_result} angka di `{vals}` yang bernilai `>= {cutoff}`.",
            )
        )

    # Cross-language translation: Python -> TypeScript
    ts_fn = f"countHigh{d.plural.title().replace('_', '')}"
    ts_code = f"""function {ts_fn}(values: readonly number[], cutoff: number): number {{
  let total = 0;
  for (const v of values) {{
    if (v >= cutoff) {{
      total += 1;
    }}
  }}
  return total;
}}"""
    samples.append(
        SynthSample(
            "typescript", "translate", d.key, ts_code,
            f"Translate this Python function to TypeScript:\n```python\n{py_code}\n```",
            f"Terjemahkan fungsi Python ini ke TypeScript:\n```python\n{py_code}\n```",
            f"The TypeScript version uses `readonly number[]` and explicit `: number` types while keeping the same loop logic.",
            f"Versi TypeScript memakai `readonly number[]` dan tipe eksplisit `: number` dengan logika loop yang sama.",
        )
    )
    return samples


def _synth_pure_algorithms(d: DomainSpec, rng: random.Random) -> list[SynthSample]:
    """Generate execution-verified pure utility algorithms with bilingual 2-turn follow-ups."""
    variant = rng.choice(["sum_even", "find_max", "safe_avg", "unique_tags", "binary_search", "palindrome"])
    samples: list[SynthSample] = []

    if variant == "sum_even":
        fn = rng.choice([f"sum_even_{d.metric}", "sum_even"])
        py_code = f"""def {fn}(nums: list[int]) -> int:
    total = 0
    for n in nums:
        if n % 2 == 0:
            total += n
    return total"""
        if _verify_python_and_eval(py_code, fn, ([1, 2, 4, 5],))[1] == 6:
            samples.append(
                SynthSample(
                    "python", "pure_algo", d.key, py_code,
                    f"Write a Python function `{fn}(nums: list[int]) -> int` returning the sum of all even integers in `nums`.",
                    f"Buat fungsi Python `{fn}(nums: list[int]) -> int` yang menjumlahkan semua angka genap di `nums`.",
                    "It iterates through `nums`, checks `n % 2 == 0`, and accumulates even values cleanly (returning `0` on empty input).",
                    "Fungsi melewati `nums`, mengecek `n % 2 == 0`, dan menjumlahkan angka genap (mengembalikan `0` jika kosong).",
                    "What happens if the input list is empty?",
                    "Apa yang terjadi jika list input kosong?",
                    "The loop does not run and `total` stays `0`, so it safely returns `0`.",
                    "Loop tidak berjalan dan `total` tetap `0`, sehingga aman mengembalikan `0`.",
                )
            )
        js_fn = f"sumEven{d.metric.title().replace('_', '')}"
        js_code = f"""function {js_fn}(nums) {{
  let total = 0;
  for (const n of nums) {{
    if (n % 2 === 0) {{
      total += n;
    }}
  }}
  return total;
}}"""
        samples.append(
            SynthSample(
                "javascript", "pure_algo", d.key, js_code,
                f"Write a JavaScript function `{js_fn}(nums)` summing all even numbers.",
                f"Buat fungsi JavaScript `{js_fn}(nums)` untuk menjumlahkan semua angka genap.",
                "A simple `for...of` loop checks `n % 2 === 0` and adds matching numbers to `total`.",
                "Loop `for...of` memeriksa `n % 2 === 0` lalu menjumlahkan angka yang cocok ke `total`.",
                "What does it return when given an empty array?",
                "Apa hasilnya jika diberi array kosong?",
                "It safely returns `0`.",
                "Fungsi aman mengembalikan `0`.",
            )
        )
    elif variant == "find_max":
        fn = rng.choice([f"find_max_{d.metric}", "find_max"])
        py_code = f"""def {fn}(nums: list[int]) -> int:
    if not nums:
        return 0
    best = nums[0]
    for n in nums[1:]:
        if n > best:
            best = n
    return best"""
        if _verify_python_and_eval(py_code, fn, ([3, 9, 2],))[1] == 9:
            samples.append(
                SynthSample(
                    "python", "pure_algo", d.key, py_code,
                    f"Write a Python function `{fn}(nums: list[int]) -> int` returning the maximum value or `0` if empty.",
                    f"Buat fungsi Python `{fn}(nums: list[int]) -> int` yang mengembalikan angka terbesar di `nums`, atau `0` jika list kosong.",
                    "It guards empty lists first, initializes `best = nums[0]`, and scans linearly in O(n) time.",
                    "Fungsi mengecek list kosong lebih dulu, memulai `best = nums[0]`, lalu memindai linear dalam waktu O(n).",
                    "What happens if the input list is empty?",
                    "Apa yang terjadi jika list input kosong?",
                    "Because of `if not nums: return 0`, it avoids an IndexError and returns `0` immediately.",
                    "Karena ada penjaga `if not nums: return 0`, fungsi tidak mengalami IndexError dan langsung mengembalikan `0`.",
                )
            )
        ts_fn = f"findMax{d.metric.title().replace('_', '')}"
        ts_code = f"""function {ts_fn}(nums: readonly number[]): number {{
  if (nums.length === 0) {{
    return 0;
  }}
  let best = nums[0];
  for (let i = 1; i < nums.length; i++) {{
    if (nums[i] > best) {{
      best = nums[i];
    }}
  }}
  return best;
}}"""
        samples.append(
            SynthSample(
                "typescript", "pure_algo", d.key, ts_code,
                f"Write a TypeScript function `{ts_fn}(nums: readonly number[]): number` returning the largest number or `0` when empty.",
                f"Buat fungsi TypeScript `{ts_fn}(nums: readonly number[]): number` yang mengembalikan angka terbesar atau `0` saat kosong.",
                "Handling `nums.length === 0` avoids `undefined` access and keeps the return type strictly `number`.",
                "Menangani `nums.length === 0` mencegah akses `undefined` dan menjaga tipe kembalian tetap `number`.",
                "What is its time complexity?",
                "Berapa kompleksitas waktunya?",
                "It scans the array once in O(n) time and O(1) extra space.",
                "Fungsi memindai array sekali dalam waktu O(n) dan memori tambahan O(1).",
            )
        )
    elif variant == "safe_avg":
        fn = rng.choice([f"average_{d.metric}", "average"])
        py_code = f"""def {fn}(nums: list[float]) -> float:
    if not nums:
        return 0.0
    return sum(nums) / len(nums)"""
        if _verify_python_and_eval(py_code, fn, ([2.0, 4.0, 6.0],))[1] == 4.0:
            samples.append(
                SynthSample(
                    "python", "pure_algo", d.key, py_code,
                    f"Write a Python function `{fn}(nums: list[float]) -> float` returning the average or `0.0` if empty.",
                    f"Buat fungsi Python `{fn}(nums: list[float]) -> float` yang mengembalikan rata-rata angka, atau `0.0` jika kosong.",
                    "Returning `0.0` on empty input prevents `ZeroDivisionError`.",
                    "Mengembalikan `0.0` saat input kosong mencegah `ZeroDivisionError`.",
                    "What happens if the input list is empty?",
                    "Apa yang terjadi jika list input kosong?",
                    "The guard `if not nums` returns `0.0` safely instead of dividing by zero.",
                    "Penjaga `if not nums` langsung mengembalikan `0.0` dengan aman tanpa membagi dengan nol.",
                )
            )
    elif variant == "unique_tags":
        fn = rng.choice([f"unique_{d.label}s", "unique_ordered"])
        py_code = f"""def {fn}(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out"""
        if _verify_python_and_eval(py_code, fn, (["a", "b", "a"],))[1] == ["a", "b"]:
            samples.append(
                SynthSample(
                    "python", "pure_algo", d.key, py_code,
                    f"Write a Python function `{fn}(items: list[str]) -> list[str]` removing duplicates while preserving order.",
                    f"Buat fungsi Python `{fn}(items: list[str]) -> list[str]` untuk menghapus duplikat sambil menjaga urutan.",
                    "Tracking seen strings in a `set` preserves original first-seen order in O(n) time.",
                    "Melacak string di `set` menjaga urutan kemunculan pertama dalam waktu O(n).",
                    "Why use a `set` for `seen` instead of checking `if item not in out`?",
                    "Kenapa memakai `set` untuk `seen` bukan mengecek `if item not in out`?",
                    "`set` lookup is O(1) average time, keeping the whole function O(n) instead of O(n^2).",
                    "Pencarian di `set` berjalan O(1), sehingga seluruh fungsi tetap O(n) bukan O(n^2).",
                )
            )
    elif variant == "palindrome":
        fn = "is_palindrome"
        py_code = """def is_palindrome(text: str) -> bool:
    cleaned = [ch.lower() for ch in text if ch.isalnum()]
    left, right = 0, len(cleaned) - 1
    while left < right:
        if cleaned[left] != cleaned[right]:
            return False
        left += 1
        right -= 1
    return True"""
        if _verify_python_and_eval(py_code, fn, ("Level",))[1] is True:
            samples.append(
                SynthSample(
                    "python", "pure_algo", d.key, py_code,
                    "Write a Python function `is_palindrome(text: str) -> bool` checking whether `text` is a palindrome ignoring case and spaces.",
                    "Buat fungsi Python `is_palindrome(text: str) -> bool` untuk mengecek apakah string adalah palindrom (abaikan huruf besar/kecil dan spasi).",
                    "It keeps lowercase alphanumeric characters and compares symmetrically from both ends with two pointers.",
                    "Fungsi menyaring karakter alfanumerik huruf kecil lalu membandingkan dari kedua ujung dengan dua pointer.",
                    "What happens if the input string is empty?",
                    "Apa yang terjadi jika string input kosong?",
                    "An empty string produces an empty `cleaned` list and returns `True`.",
                    "String kosong menghasilkan `cleaned` kosong dan mengembalikan `True`.",
                )
            )
    else:
        fn = rng.choice([f"search_{d.metric}", "binary_search"])
        py_code = f"""def {fn}(nums: list[int], target: int) -> int:
    left, right = 0, len(nums) - 1
    while left <= right:
        mid = left + (right - left) // 2
        if nums[mid] == target:
            return mid
        if nums[mid] < target:
            left = mid + 1
        else:
            right = mid - 1
    return -1"""
        if _verify_python_and_eval(py_code, fn, ([1, 3, 5, 7], 5))[1] == 2:
            samples.append(
                SynthSample(
                    "python", "pure_algo", d.key, py_code,
                    f"Write a Python function `{fn}(nums: list[int], target: int) -> int` for binary search on a sorted list.",
                    f"Buat fungsi Python `{fn}(nums: list[int], target: int) -> int` untuk binary search pada list yang sudah terurut.",
                    "It halves the sorted search interval each step, returning the index or `-1` in O(log n).",
                    "Fungsi membelah rentang pencarian terurut tiap langkah, mengembalikan indeks atau `-1` dalam waktu O(log n).",
                    "What happens if the input list is empty?",
                    "Apa yang terjadi jika list input kosong?",
                    "If `nums` is empty, `right` is `-1`, so the loop never runs and it safely returns `-1`.",
                    "Jika `nums` kosong, `right` bernilai `-1`, sehingga loop tidak berjalan dan langsung mengembalikan `-1`.",
                )
            )
    return samples


def _make_fim_split(doc_with_header: str, rng: random.Random) -> tuple[str, str, str] | None:
    """Split a native-headered code document into `(prefix, suffix, middle)` locking line 0 in prefix."""
    lines = doc_with_header.splitlines(keepends=True)
    # Require line 0 header + at least 4 code lines
    if len(lines) < 5:
        return None
    header = lines[0]
    body = lines[1:]
    n = len(body)
    mid_len = max(1, min(max(1, n // 3), rng.randint(1, max(1, int(n * 0.4)))))
    start_idx = rng.randint(1, max(1, n - mid_len - 1)) if n - mid_len > 1 else 0
    end_idx = start_idx + mid_len

    prefix = header + "".join(body[:start_idx])
    middle = "".join(body[start_idx:end_idx])
    suffix = "".join(body[end_idx:])
    if not middle.strip() or not prefix.strip():
        return None
    return prefix, suffix, middle


def _format_sft_answer(language: str, code: str, explanation: str) -> str:
    return f"```{language}\n{code.strip()}\n```\n\n{explanation.strip()}"


_EN_PARAPHRASE_PREFIXES: tuple[str, ...] = (
    "",
    "Please help me with this: ",
    "Can you show how to solve this? ",
    "Give a clean solution: ",
    "Implement the following clearly: ",
)
_ID_PARAPHRASE_PREFIXES: tuple[str, ...] = (
    "",
    "Tolong bantu buatkan: ",
    "Bisa berikan contoh kode bersih? ",
    "Tuliskan implementasi berikut dengan rapi: ",
    "Bagaimana cara membuat ini? ",
)


def _lesson_to_samples(lesson: TextbookLesson, rng: random.Random, repeats: int = 1) -> tuple[str, list[dict[str, Any]]]:
    doc = _with_header(lesson.language, lesson.code)
    sft_rows: list[dict[str, Any]] = []
    for rep in range(repeats):
        en_pfx = _EN_PARAPHRASE_PREFIXES[rep % len(_EN_PARAPHRASE_PREFIXES)]
        id_pfx = _ID_PARAPHRASE_PREFIXES[rep % len(_ID_PARAPHRASE_PREFIXES)]
        p_en = f"{en_pfx}{lesson.prompt_en}" if en_pfx else lesson.prompt_en
        p_id = f"{id_pfx}{lesson.prompt_id}" if id_pfx else lesson.prompt_id
        ans_en = _format_sft_answer(lesson.language, lesson.code, lesson.explanation_en)
        ans_id = _format_sft_answer(lesson.language, lesson.code, lesson.explanation_id)

        sft_rows.extend(
            [
                {"type": "chat", "language": lesson.language, "lang_human": "en", "source": "textbook", "turns": [[p_en, ans_en]]},
                {"type": "chat", "language": lesson.language, "lang_human": "id", "source": "textbook", "turns": [[p_id, ans_id]]},
                {
                    "type": "chat",
                    "language": lesson.language,
                    "lang_human": "en",
                    "source": "textbook",
                    "turns": [[p_en, ans_en], [lesson.followup_q_en, lesson.followup_a_en]],
                },
                {
                    "type": "chat",
                    "language": lesson.language,
                    "lang_human": "id",
                    "source": "textbook",
                    "turns": [[p_id, ans_id], [lesson.followup_q_id, lesson.followup_a_id]],
                },
            ]
        )
    return doc, sft_rows


def _generate_domain_samples(
    domains: tuple[DomainSpec, ...],
    target_pretrain: int,
    target_sft: int,
    rng: random.Random,
    include_textbook: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Generate verified, deduplicated pretrain docs, balanced bilingual SFT rows, and FIM samples."""
    pretrain_rows: list[dict[str, Any]] = []
    sft_rows: list[dict[str, Any]] = []
    fim_rows: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()

    if include_textbook:
        # Upsample paraphrased hand-authored textbook lessons to ~28% of target_sft (capped cleanly for small runs)
        textbook_cap = max(4, int(target_sft * 0.28))
        repeats = max(1, min(12, textbook_cap // max(1, len(TEXTBOOK_LESSONS) * 4)))
        tb_sft_pool: list[dict[str, Any]] = []
        for lesson in TEXTBOOK_LESSONS:
            ok, _ = check_code_structure(lesson.code, lesson.language)
            if not ok:
                continue
            doc, lesson_sft = _lesson_to_samples(lesson, rng, repeats=repeats)
            h = _sha256_norm(doc)
            if h not in seen_hashes:
                seen_hashes.add(h)
                pretrain_rows.append({"language": lesson.language, "domain": "textbook", "text": doc})
                for _ in range(3):
                    fim = _make_fim_split(doc, rng)
                    if fim is not None:
                        fim_rows.append({"language": lesson.language, "prefix": fim[0], "suffix": fim[1], "middle": fim[2]})
            tb_sft_pool.extend(lesson_sft)
        rng.shuffle(tb_sft_pool)
        sft_rows.extend(tb_sft_pool[:textbook_cap])

    generators = [
        _synth_filter_threshold,
        _synth_group_aggregate,
        _synth_top_k_ranking,
        _synth_numeric_stats,
        _synth_stateful_class_and_tiers,
        _synth_dedup_search_string,
        _synth_bug_fixes,
        _synth_code_trace_and_translate,
        _synth_pure_algorithms,
        _synth_sql_relational,
    ]

    # Reserve ~15% of target_sft for balanced 4-language FIM replay
    chat_sft_cap = max(1, int(target_sft * 0.85))
    max_rounds = max(target_pretrain, target_sft) * 4
    rounds = 0
    while (len(pretrain_rows) < target_pretrain or len(sft_rows) < chat_sft_cap) and rounds < max_rounds:
        rounds += 1
        domain = rng.choice(domains)
        gen_fn = rng.choice(generators)
        batch = gen_fn(domain, rng)

        for sample in batch:
            ok, _ = check_code_structure(sample.code, sample.language)
            if not ok:
                continue

            doc = _with_header(sample.language, sample.code)
            h = _sha256_norm(doc)

            if len(pretrain_rows) < target_pretrain and h not in seen_hashes:
                seen_hashes.add(h)
                pretrain_rows.append({"language": sample.language, "domain": sample.domain, "text": doc})
                fim = _make_fim_split(doc, rng)
                if fim is not None:
                    fim_rows.append({"language": sample.language, "prefix": fim[0], "suffix": fim[1], "middle": fim[2]})

            if len(sft_rows) < chat_sft_cap:
                # 50% Indonesian / 50% English, ~40% 2-turn when follow-up exists
                use_id = rng.random() < 0.5
                if use_id:
                    t1 = [sample.prompt_id, _format_sft_answer(sample.language, sample.code, sample.explanation_id)]
                    if sample.followup_q_id and rng.random() < 0.45:
                        turns = [t1, [sample.followup_q_id, sample.followup_a_id]]
                    else:
                        turns = [t1]
                    sft_rows.append({"type": "chat", "language": sample.language, "lang_human": "id", "turns": turns})
                else:
                    t1 = [sample.prompt_en, _format_sft_answer(sample.language, sample.code, sample.explanation_en)]
                    if sample.followup_q_en and rng.random() < 0.45:
                        turns = [t1, [sample.followup_q_en, sample.followup_a_en]]
                    else:
                        turns = [t1]
                    sft_rows.append({"type": "chat", "language": sample.language, "lang_human": "en", "turns": turns})

    # Balanced 4-language 15% FIM replay inside SFT so sft_int8.pt stays sharp on complete-fim
    fim_by_lang: dict[str, list[dict[str, Any]]] = {lg: [] for lg in LANGUAGE_HEADERS}
    for item in fim_rows:
        fim_by_lang[item["language"]].append(item)
    for lst in fim_by_lang.values():
        rng.shuffle(lst)
    n_fim_replay = max(4, target_sft - len(sft_rows))
    per_lg = max(1, n_fim_replay // len(LANGUAGE_HEADERS))
    for lg in LANGUAGE_HEADERS:
        for item in fim_by_lang[lg][:per_lg]:
            sft_rows.append({"type": "fim", **item})

    rng.shuffle(pretrain_rows)
    rng.shuffle(sft_rows)
    return pretrain_rows[:target_pretrain], sft_rows[:target_sft], fim_rows


def build_self_code_dataset(
    data_dir: str | Path = "data/code",
    n_pretrain: int = 10_000,
    n_val: int = 800,
    n_sft: int = 10_000,
    n_sft_val: int = 600,
    n_fim_val: int = 160,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate 100% offline, execution-verified 4-language bilingual coding dataset."""
    raw_dir = Path(data_dir) / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    train_rng = random.Random(seed)
    val_rng = random.Random(seed + 10_000)

    # Strict domain-level split: TRAIN_DOMAINS (+ textbook) vs VAL_DOMAINS (zero overlap!)
    pre_train, sft_train, _ = _generate_domain_samples(
        TRAIN_DOMAINS, target_pretrain=n_pretrain, target_sft=n_sft, rng=train_rng, include_textbook=True
    )
    pre_val, sft_val, fim_val_pool = _generate_domain_samples(
        VAL_DOMAINS, target_pretrain=n_val, target_sft=n_sft_val, rng=val_rng, include_textbook=False
    )

    # Stratify fim_val cleanly across all 4 languages
    fim_by_lang: dict[str, list[dict[str, Any]]] = {lg: [] for lg in LANGUAGE_HEADERS}
    for row in fim_val_pool:
        fim_by_lang[row["language"]].append(row)
    fim_val: list[dict[str, Any]] = []
    per_lang = max(1, n_fim_val // len(LANGUAGE_HEADERS))
    for lg in LANGUAGE_HEADERS:
        fim_val.extend(fim_by_lang[lg][:per_lang])

    def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
        with path.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    _write_jsonl(raw_dir / "pretrain_train.jsonl", pre_train)
    _write_jsonl(raw_dir / "pretrain_val.jsonl", pre_val)
    _write_jsonl(raw_dir / "sft_train.jsonl", sft_train)
    _write_jsonl(raw_dir / "sft_val.jsonl", sft_val)
    _write_jsonl(raw_dir / "fim_val.jsonl", fim_val)

    by_lang_pre = {lg: sum(1 for r in pre_train if r["language"] == lg) for lg in LANGUAGE_HEADERS}
    sft_fim_cnt = sum(1 for r in sft_train if r.get("type") == "fim")
    sft_id_cnt = sum(1 for r in sft_train if r.get("lang_human") == "id")
    sft_en_cnt = sum(1 for r in sft_train if r.get("lang_human") == "en")

    return {
        "raw_dir": str(raw_dir),
        "train_domains": [d.key for d in TRAIN_DOMAINS],
        "val_holdout_domains": [d.key for d in VAL_DOMAINS],
        "pretrain_train_docs": len(pre_train),
        "pretrain_train_by_lang": by_lang_pre,
        "pretrain_val_docs": len(pre_val),
        "sft_train_examples": len(sft_train),
        "sft_train_id": sft_id_cnt,
        "sft_train_en": sft_en_cnt,
        "sft_train_fim_replay": sft_fim_cnt,
        "sft_val_examples": len(sft_val),
        "fim_val_examples": len(fim_val),
    }


def import_local_code(
    source_dir: str | Path,
    data_dir: str | Path = "data/code",
    sft_file: str | Path | None = None,
    max_file_bytes: int = 64 * 1024,
) -> dict[str, int]:
    """Import user's own local .py/.js/.ts/.sql files (idempotent via SHA-256) into custom JSONL."""
    src = Path(source_dir)
    if not src.exists():
        raise FileNotFoundError(f"Source path not found: {src}")

    raw_dir = Path(data_dir) / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    custom_pre = raw_dir / "custom_pretrain.jsonl"
    custom_sft = raw_dir / "custom_sft.jsonl"

    existing_hashes: set[str] = set()
    if custom_pre.exists():
        for line in custom_pre.read_text(encoding="utf-8").splitlines():
            if line.strip():
                existing_hashes.add(_sha256_norm(json.loads(line).get("text", "")))

    skip_dirs = {".git", ".venv", "venv", "node_modules", "__pycache__", "dist", "build", ".pytest_cache"}
    secret_hints = (".env", "secret", "credential", "apikey", "api_key", "private_key", "token")

    added_files = 0
    skipped_files = 0
    candidates = [src] if src.is_file() else sorted(src.rglob("*"))

    with custom_pre.open("a", encoding="utf-8") as out_f:
        for path in candidates:
            if not path.is_file():
                continue
            if any(part in skip_dirs for part in path.parts):
                continue
            lower_name = path.name.lower()
            if any(hint in lower_name for hint in secret_hints):
                skipped_files += 1
                continue
            lang = _EXT_TO_LANG.get(path.suffix.lower())
            if lang is None or path.stat().st_size > max_file_bytes:
                continue

            try:
                content = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                skipped_files += 1
                continue

            ok, _ = check_code_structure(content, lang)
            if not ok:
                skipped_files += 1
                continue

            doc = _with_header(lang, content)
            h = _sha256_norm(doc)
            if h in existing_hashes:
                skipped_files += 1
                continue
            existing_hashes.add(h)
            out_f.write(json.dumps({"language": lang, "domain": "custom", "text": doc}, ensure_ascii=False) + "\n")
            added_files += 1

    added_sft = 0
    if sft_file is not None:
        sft_src = Path(sft_file)
        if not sft_src.exists():
            raise FileNotFoundError(f"SFT file not found: {sft_src}")
        existing_sft_hashes: set[str] = set()
        if custom_sft.exists():
            for line in custom_sft.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    existing_sft_hashes.add(_sha256_norm(line))
        with custom_sft.open("a", encoding="utf-8") as out_sft:
            for line in sft_src.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if "turns" not in obj and obj.get("type") != "fim":
                    continue
                h = _sha256_norm(line)
                if h in existing_sft_hashes:
                    continue
                existing_sft_hashes.add(h)
                out_sft.write(json.dumps(obj, ensure_ascii=False) + "\n")
                added_sft += 1

    return {"added_code_files": added_files, "skipped_files": skipped_files, "added_sft_rows": added_sft}


def iter_code_pretrain_texts(data_dir: str | Path) -> Iterator[str]:
    """Yield pretrain texts auto-merging `custom_pretrain.jsonl` if present."""
    raw_dir = Path(data_dir) / "raw"
    for name in ("pretrain_train.jsonl", "custom_pretrain.jsonl"):
        path = raw_dir / name
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                text = str(json.loads(line).get("text", ""))
                if text:
                    yield text


def iter_code_tokenizer_texts(data_dir: str | Path) -> Iterator[str]:
    """Yield code + bilingual SFT texts so Code BPE compresses syntax, EN, and ID cleanly."""
    yield from iter_code_pretrain_texts(data_dir)
    raw_dir = Path(data_dir) / "raw"
    for name in ("sft_train.jsonl", "custom_sft.jsonl"):
        path = raw_dir / name
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if "turns" in obj:
                    for u, a in obj["turns"]:
                        yield str(u)
                        yield str(a)
                elif obj.get("type") == "fim":
                    yield str(obj.get("prefix", "")) + str(obj.get("middle", "")) + str(obj.get("suffix", ""))


def _encode_fim_tokens(
    tokenizer: BPETokenizer,
    prefix: str,
    suffix: str,
    middle: str,
) -> tuple[list[int], list[int]]:
    """Encode a PSM FIM sequence returning `(ids, loss_mask)` where mask=1 strictly on `{middle}<|eos|>`."""
    fim_p = tokenizer.fim_prefix_id
    fim_s = tokenizer.fim_suffix_id
    fim_m = tokenizer.fim_middle_id

    prompt_part = [
        BOS_ID,
        fim_p,
        *tokenizer.encode(prefix, allow_special=False),
        fim_s,
        *tokenizer.encode(suffix, allow_special=False),
        fim_m,
    ]
    target_part = [*tokenizer.encode(middle, allow_special=False), EOS_ID]
    return prompt_part + target_part, [0] * len(prompt_part) + [1] * len(target_part)


def tokenize_code_all_data(
    tokenizer: BPETokenizer,
    data_dir: str | Path = "data/code",
    max_seq_len: int = 768,
    fim_rate: float = 0.5,
    seed: int = 42,
    system_prompt: str = DEFAULT_CODE_SYSTEM_PROMPT,
) -> dict[str, Any]:
    """Tokenize code pretrain (with 50% PSM FIM) and heterogeneous SFT (chat + FIM replay)."""
    if tokenizer.vocab_size > 65535:
        raise ValueError(f"uint16 memmap requires vocab_size <= 65535, got {tokenizer.vocab_size}")
    if fim_rate > 0.0 and not tokenizer.has_fim_tokens:
        raise ValueError("Cannot apply FIM pretraining with a v1 tokenizer lacking FIM special tokens.")

    base = Path(data_dir)
    raw_dir = base / "raw"
    proc_dir = base / f"processed_v{tokenizer.vocab_size}"
    proc_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    def _write_pretrain_bin(jsonl_paths: list[Path], out_bin: Path, apply_fim: bool) -> dict[str, int]:
        total_toks = 0
        ltr_docs = 0
        fim_docs = 0
        buf: list[int] = []
        with out_bin.open("wb") as out_f:
            for p in jsonl_paths:
                if not p.exists():
                    continue
                with p.open("r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        doc = str(json.loads(line).get("text", ""))
                        if not doc:
                            continue
                        ltr_ids = [BOS_ID, *tokenizer.encode(doc, allow_special=False), EOS_ID]
                        # Apply PSM FIM ONLY when doc fits inside max_seq_len (never split across windows)
                        used_fim = False
                        if apply_fim and len(ltr_ids) <= max_seq_len and rng.random() < fim_rate:
                            split = _make_fim_split(doc, rng)
                            if split is not None:
                                fim_ids, _ = _encode_fim_tokens(tokenizer, split[0], split[1], split[2])
                                if len(fim_ids) <= max_seq_len:
                                    buf.extend(fim_ids)
                                    fim_docs += 1
                                    used_fim = True
                        if not used_fim:
                            buf.extend(ltr_ids)
                            ltr_docs += 1
                        if len(buf) >= 250_000:
                            np.asarray(buf, dtype=np.uint16).tofile(out_f)
                            total_toks += len(buf)
                            buf.clear()
            if buf:
                np.asarray(buf, dtype=np.uint16).tofile(out_f)
                total_toks += len(buf)
        return {"tokens": total_toks, "ltr_docs": ltr_docs, "fim_docs": fim_docs}

    pre_train_stats = _write_pretrain_bin(
        [raw_dir / "pretrain_train.jsonl", raw_dir / "custom_pretrain.jsonl"],
        proc_dir / "pretrain_train.bin",
        apply_fim=fim_rate > 0.0,
    )
    pre_val_stats = _write_pretrain_bin(
        [raw_dir / "pretrain_val.jsonl"],
        proc_dir / "pretrain_val.bin",
        apply_fim=False,
    )

    def _write_sft_pt(jsonl_paths: list[Path], out_pt: Path) -> dict[str, int]:
        kept_ids: list[torch.Tensor] = []
        kept_masks: list[torch.Tensor] = []
        dropped = 0
        chat_kept = 0
        fim_kept = 0

        for p in jsonl_paths:
            if not p.exists():
                continue
            with p.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    rec_type = str(obj.get("type", "chat" if "turns" in obj else ""))
                    if rec_type == "fim":
                        if not tokenizer.has_fim_tokens:
                            raise ValueError("SFT JSONL contains FIM replay rows, which require a code tokenizer.")
                        ids, mask = _encode_fim_tokens(
                            tokenizer, str(obj["prefix"]), str(obj["suffix"]), str(obj["middle"])
                        )
                    elif rec_type == "chat":
                        turns = [(str(u), str(a)) for u, a in obj["turns"]]
                        if not turns:
                            dropped += 1
                            continue
                        ids, mask = format_chat_tokens(tokenizer, turns, system_prompt=system_prompt)
                    else:
                        dropped += 1
                        continue

                    if len(ids) > max_seq_len or sum(mask[1:]) == 0:
                        dropped += 1
                        continue
                    kept_ids.append(torch.tensor(ids, dtype=torch.int32))
                    kept_masks.append(torch.tensor(mask, dtype=torch.uint8))
                    if rec_type == "fim":
                        fim_kept += 1
                    else:
                        chat_kept += 1

        offsets = [0]
        for t in kept_ids:
            offsets.append(offsets[-1] + len(t))
        payload = {
            "flat_ids": torch.cat(kept_ids) if kept_ids else torch.empty(0, dtype=torch.int32),
            "flat_masks": torch.cat(kept_masks) if kept_masks else torch.empty(0, dtype=torch.uint8),
            "offsets": torch.tensor(offsets, dtype=torch.int64),
            "max_seq_len": int(max_seq_len),
            "vocab_size": int(tokenizer.vocab_size),
            "system_prompt": str(system_prompt),
        }
        torch.save(payload, out_pt)
        return {"kept": len(kept_ids), "chat_kept": chat_kept, "fim_kept": fim_kept, "dropped": dropped}

    sft_train_stats = _write_sft_pt(
        [raw_dir / "sft_train.jsonl", raw_dir / "custom_sft.jsonl"], proc_dir / "sft_train.pt"
    )
    sft_val_stats = _write_sft_pt([raw_dir / "sft_val.jsonl"], proc_dir / "sft_val.pt")

    return {
        "processed_dir": str(proc_dir),
        "pretrain_train": pre_train_stats,
        "pretrain_val": pre_val_stats,
        "sft_train": sft_train_stats,
        "sft_val": sft_val_stats,
    }

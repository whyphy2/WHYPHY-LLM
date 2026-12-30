"""Automated code evaluation harness with per-language lexer and hardened Python sandbox.

Evaluates:
1. Per-language token-weighted validation perplexity (Python, JS, TS, SQL).
2. 24 deterministic dual-mode coding prompts (3 EN + 3 ID per language), auto-switching
   between `base_prefix` (pretrain checkpoints) and `chat_prompt` (SFT checkpoints).
3. Python `ast.parse()` + hardened isolated-subprocess functional tests (strict AST node
   & attribute allowlist, capped safe_range, RLIMIT_CPU, 2s timeout).
4. Language-specific comment/string-aware delimiter & keyword checks for JS, TS, SQL.
5. Fill-in-the-Middle (FIM) completion evaluation on held-out `fim_val.jsonl`.
"""

from __future__ import annotations

import ast
import json
import math
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from mini_llm.device import resolve_device
from mini_llm.generate import (
    DEFAULT_CODE_SYSTEM_PROMPT,
    generate_completion,
    generate_fim,
    generate_tokens,
    resolve_system_prompt,
)
from mini_llm.data import format_chat_prompt_ids
from mini_llm.model import MiniLLM
from mini_llm.quantize import load_checkpoint
from mini_llm.tokenizer import BOS_ID, EOS_ID, EOT_ID, BPETokenizer

SUPPORTED_LANGUAGES: tuple[str, ...] = ("python", "javascript", "typescript", "sql")

_LANGUAGE_KEYWORD_PATTERNS: dict[str, re.Pattern[str]] = {
    "python": re.compile(r"\b(def|class|return|for|while|if|elif|else|import)\b"),
    "javascript": re.compile(r"\b(function|const|let|var|return|class|for|while|if|async)\b|=>"),
    "typescript": re.compile(r"\b(function|interface|type|const|let|return|class|readonly|enum)\b|=>"),
    "sql": re.compile(r"\b(SELECT|FROM|CREATE|WITH|INSERT|UPDATE|DELETE|JOIN|GROUP\s+BY)\b", re.IGNORECASE),
}

_FENCE_RE = re.compile(r"```(?:[A-Za-z0-9_+-]*)[ \t]*\n(.*?)```", re.DOTALL)


def extract_code_block(text: str, language: str | None = None) -> str:
    """Extract the first fenced markdown code block, falling back to stripped raw text."""
    matches = _FENCE_RE.findall(text)
    if matches:
        return matches[0].strip()
    # Handle truncated unclosed fence gracefully
    open_idx = text.find("```")
    if open_idx != -1:
        after = text[open_idx + 3 :]
        nl = after.find("\n")
        if nl != -1:
            return after[nl + 1 :].strip()
    return text.strip()


def _strip_comments_and_strings(code: str, language: str) -> tuple[str, bool]:
    """Per-language comment/string stripper returning `(skeleton_code, quotes_and_comments_closed)`.

    Language rules are strictly isolated:
    - python: `#` comments, `'...'`, `"..."`, `'''...'''`, `\"\"\"...\"\"\"` with `\\` escape.
    - javascript / typescript: `//` and `/* */` comments ONLY (never `--` so `i--` works!),
      `'...'`, `"..."`, and backtick template strings with `\\` escape.
    - sql: `--` and `/* */` comments, `'...'` strings with `''` escaping, `"..."` identifiers.
    """
    lang = language.lower().strip()
    out: list[str] = []
    i = 0
    n = len(code)

    while i < n:
        ch = code[i]
        nxt = code[i + 1] if i + 1 < n else ""

        if lang == "python":
            if ch == "#":
                while i < n and code[i] != "\n":
                    i += 1
                continue
            if code[i : i + 3] in {"'''", '"""'}:
                delim = code[i : i + 3]
                i += 3
                closed = False
                while i < n:
                    if code[i] == "\\":
                        i += 2
                        continue
                    if code[i : i + 3] == delim:
                        i += 3
                        closed = True
                        break
                    i += 1
                if not closed:
                    return "".join(out), False
                out.append(" ")
                continue
            if ch in {"'", '"'}:
                quote = ch
                i += 1
                closed = False
                while i < n:
                    if code[i] == "\\":
                        i += 2
                        continue
                    if code[i] == quote:
                        i += 1
                        closed = True
                        break
                    if code[i] == "\n":
                        break
                    i += 1
                if not closed:
                    return "".join(out), False
                out.append(" ")
                continue

        elif lang in {"javascript", "typescript"}:
            if ch == "/" and nxt == "/":
                while i < n and code[i] != "\n":
                    i += 1
                continue
            if ch == "/" and nxt == "*":
                i += 2
                closed = False
                while i + 1 < n:
                    if code[i] == "*" and code[i + 1] == "/":
                        i += 2
                        closed = True
                        break
                    i += 1
                if not closed:
                    return "".join(out), False
                out.append(" ")
                continue
            if ch in {"'", '"', "`"}:
                quote = ch
                i += 1
                closed = False
                while i < n:
                    if code[i] == "\\":
                        i += 2
                        continue
                    if code[i] == quote:
                        i += 1
                        closed = True
                        break
                    if quote != "`" and code[i] == "\n":
                        break
                    i += 1
                if not closed:
                    return "".join(out), False
                out.append(" ")
                continue

        elif lang == "sql":
            if ch == "-" and nxt == "-":
                while i < n and code[i] != "\n":
                    i += 1
                continue
            if ch == "/" and nxt == "*":
                i += 2
                closed = False
                while i + 1 < n:
                    if code[i] == "*" and code[i + 1] == "/":
                        i += 2
                        closed = True
                        break
                    i += 1
                if not closed:
                    return "".join(out), False
                out.append(" ")
                continue
            if ch == "'":
                i += 1
                closed = False
                while i < n:
                    if code[i] == "'":
                        if i + 1 < n and code[i + 1] == "'":
                            i += 2
                            continue
                        i += 1
                        closed = True
                        break
                    i += 1
                if not closed:
                    return "".join(out), False
                out.append(" ")
                continue
            if ch == '"':
                i += 1
                closed = False
                while i < n:
                    if code[i] == '"':
                        if i + 1 < n and code[i + 1] == '"':
                            i += 2
                            continue
                        i += 1
                        closed = True
                        break
                    i += 1
                if not closed:
                    return "".join(out), False
                out.append(" ")
                continue

        out.append(ch)
        i += 1

    return "".join(out), True


def check_code_structure(code: str, language: str) -> tuple[bool, str]:
    """Validate syntax/delimiters/keywords for Python, JavaScript, TypeScript, or SQL."""
    lang = language.lower().strip()
    stripped = code.strip()
    if not stripped:
        return False, "empty"

    if lang == "python":
        try:
            ast.parse(stripped)
        except SyntaxError as exc:
            return False, f"python_syntax_error:{exc.msg}"

    skeleton, closed_ok = _strip_comments_and_strings(stripped, lang)
    if not closed_ok:
        return False, "unclosed_string_or_comment"
    if not skeleton.strip():
        return False, "comment_only"

    # Balance (), {}, [] on comment/string-free skeleton
    pairs = {")": "(", "]": "[", "}": "{"}
    openers = {"(", "[", "{"}
    stack: list[str] = []
    for ch in skeleton:
        if ch in openers:
            stack.append(ch)
        elif ch in pairs:
            if not stack or stack.pop() != pairs[ch]:
                return False, f"unmatched_closer:{ch}"
    if stack:
        return False, f"unclosed_opener:{stack[-1]}"

    kw_pat = _LANGUAGE_KEYWORD_PATTERNS.get(lang)
    if kw_pat is not None and not kw_pat.search(skeleton):
        return False, "missing_language_keyword"

    return True, "ok"


# ---------------------------------------------------------------------------
# Hardened Python AST Sandbox for Functional Eval
# ---------------------------------------------------------------------------

_ALLOWED_AST_NODES: tuple[type[ast.AST], ...] = (
    ast.Module,
    ast.FunctionDef,
    ast.arguments,
    ast.arg,
    ast.Return,
    ast.Assign,
    ast.AugAssign,
    ast.AnnAssign,
    ast.If,
    ast.For,
    ast.While,
    ast.Break,
    ast.Continue,
    ast.Pass,
    ast.Expr,
    ast.Compare,
    ast.BoolOp,
    ast.BinOp,
    ast.UnaryOp,
    ast.IfExp,
    ast.Call,
    ast.Constant,
    ast.Name,
    ast.Load,
    ast.Store,
    ast.Del,
    ast.List,
    ast.Tuple,
    ast.Set,
    ast.Dict,
    ast.Subscript,
    ast.Slice,
    ast.ListComp,
    ast.SetComp,
    ast.DictComp,
    ast.comprehension,
    ast.Attribute,
    ast.JoinedStr,
    ast.FormattedValue,
    ast.Lambda,
    ast.keyword,
    ast.And,
    ast.Or,
    ast.Not,
    ast.UAdd,
    ast.USub,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.FloorDiv,
    ast.Mod,
    ast.Pow,
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.Is,
    ast.IsNot,
    ast.In,
    ast.NotIn,
    ast.BitOr,  # Python 3.10+ type union annotations `int | None`
)

_SAFE_ATTRIBUTES: frozenset[str] = frozenset(
    {
        "append",
        "extend",
        "pop",
        "insert",
        "remove",
        "clear",
        "copy",
        "sort",
        "reverse",
        "index",
        "count",
        "get",
        "setdefault",
        "keys",
        "values",
        "items",
        "update",
        "add",
        "discard",
        "union",
        "intersection",
        "difference",
        "lower",
        "upper",
        "strip",
        "lstrip",
        "rstrip",
        "split",
        "rsplit",
        "splitlines",
        "join",
        "replace",
        "startswith",
        "endswith",
        "find",
        "isalnum",
        "isalpha",
        "isdigit",
        "isspace",
        "isupper",
        "islower",
        "title",
        "capitalize",
    }
)


def validate_safe_python_function(code: str, fn_name: str) -> tuple[str | None, str]:
    """Extract and AST-audit target `FunctionDef` against strict security allowlists."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return None, f"syntax_error:{exc.msg}"

    target_fn: ast.FunctionDef | None = None
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == fn_name:
            target_fn = node
            break
    if target_fn is None:
        # Fallback: accept first top-level FunctionDef if model picked a nearby name
        for node in tree.body:
            if isinstance(node, ast.FunctionDef):
                target_fn = node
                break
    if target_fn is None:
        return None, f"missing_function:{fn_name}"

    if target_fn.decorator_list:
        return None, "decorators_disallowed"

    # Strip type annotations before checking so `dict[str, int]` stays clean
    for node in ast.walk(target_fn):
        if not isinstance(node, _ALLOWED_AST_NODES):
            return None, f"disallowed_ast_node:{type(node).__name__}"
        if isinstance(node, ast.Name):
            if node.id.startswith("_") and node.id != "_":
                return None, f"disallowed_name:{node.id}"
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("_") or node.attr not in _SAFE_ATTRIBUTES:
                return None, f"disallowed_attribute:{node.attr}"
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            if isinstance(node.right, ast.Constant) and isinstance(node.right.value, (int, float)):
                if abs(node.right.value) > 20:
                    return None, "exponent_too_large"
            else:
                return None, "dynamic_pow_disallowed"

    return ast.unparse(target_fn), target_fn.name


_SANDBOX_RUNNER = r"""
import json, sys
try:
    import resource
    resource.setrlimit(resource.RLIMIT_CPU, (2, 2))
except Exception:
    pass

def _safe_range(*args):
    r = range(*args)
    if len(r) > 100000:
        raise ValueError("range exceeds sandbox limit")
    return r

SAFE_BUILTINS = {
    "abs": abs, "all": all, "any": any, "bool": bool, "dict": dict,
    "divmod": divmod, "enumerate": enumerate, "float": float, "int": int,
    "isinstance": isinstance, "len": len, "list": list, "max": max,
    "min": min, "range": _safe_range, "reversed": reversed, "round": round,
    "set": set, "sorted": sorted, "str": str, "sum": sum, "tuple": tuple,
    "zip": zip, "ValueError": ValueError, "ZeroDivisionError": ZeroDivisionError,
    "None": None, "True": True, "False": False,
}

payload = json.loads(sys.stdin.read())
fn_code = payload["fn_code"]
fn_name = payload["fn_name"]
cases = payload["cases"]

ns = {}
exec(compile(fn_code, "<sandbox>", "exec"), {"__builtins__": SAFE_BUILTINS}, ns)
fn = ns[fn_name]
passed = 0
for args, expected in cases:
    got = fn(*args)
    if got == expected:
        passed += 1
print(json.dumps({"passed": passed, "total": len(cases)}))
"""


def run_python_sandbox_tests(
    code: str,
    fn_name: str,
    test_cases: list[tuple[list[Any], Any]],
) -> tuple[bool, str]:
    """Safely execute audited Python function in an isolated `-I` subprocess with 2s timeout."""
    fn_source, actual_name_or_err = validate_safe_python_function(code, fn_name)
    if fn_source is None:
        return False, actual_name_or_err

    payload = json.dumps({"fn_code": fn_source, "fn_name": actual_name_or_err, "cases": test_cases})
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", _SANDBOX_RUNNER],
            input=payload,
            capture_output=True,
            text=True,
            timeout=2.0,
        )
    except subprocess.TimeoutExpired:
        return False, "timeout"
    if proc.returncode != 0:
        return False, "runtime_error"
    try:
        res = json.loads(proc.stdout.strip().splitlines()[-1])
    except Exception:
        return False, "invalid_runner_output"
    ok = int(res["passed"]) == int(res["total"]) and int(res["total"]) > 0
    return ok, f"{res['passed']}/{res['total']}"


# ---------------------------------------------------------------------------
# 24 Deterministic Dual-Mode Code Evaluation Prompts (6 per language: 3 EN + 3 ID)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CodeEvalPrompt:
    name: str
    language: str
    human_lang: str  # "en" | "id"
    base_prefix: str
    chat_prompt: str
    py_fn_name: str | None = None
    py_cases: tuple[tuple[list[Any], Any], ...] = ()


EVAL_PROMPTS: tuple[CodeEvalPrompt, ...] = (
    # --- Python (3 EN + 3 ID) ---
    CodeEvalPrompt(
        "py_sum_even_en",
        "python",
        "en",
        "# Language: python\ndef sum_even(nums: list[int]) -> int:\n    ",
        "Write a Python function `sum_even(nums: list[int]) -> int` that returns the sum of all even integers in `nums`.",
        py_fn_name="sum_even",
        py_cases=(([1, 2, 3, 4, 6], 12), ([1, 3, 5], 0), ([], 0)),
    ),
    CodeEvalPrompt(
        "py_binary_search_en",
        "python",
        "en",
        "# Language: python\ndef binary_search(nums: list[int], target: int) -> int:\n    ",
        "Write a Python function `binary_search(nums: list[int], target: int) -> int` returning the index of `target` in sorted `nums` or `-1`.",
        py_fn_name="binary_search",
        py_cases=(([1, 3, 5, 7, 9], 7, 3), ([1, 3, 5], 2, -1), ([], 5, -1)),
    ),
    CodeEvalPrompt(
        "py_unique_en",
        "python",
        "en",
        "# Language: python\ndef unique_ordered(items: list[str]) -> list[str]:\n    ",
        "Write a Python function `unique_ordered(items: list[str]) -> list[str]` that removes duplicates while preserving order.",
        py_fn_name="unique_ordered",
        py_cases=((["a", "b", "a", "c", "b"], ["a", "b", "c"]), ([], [])),
    ),
    CodeEvalPrompt(
        "py_max_val_id",
        "python",
        "id",
        "# Language: python\ndef find_max(nums: list[int]) -> int:\n    ",
        "Buat fungsi Python `find_max(nums: list[int]) -> int` yang mengembalikan angka terbesar di `nums`, atau `0` jika list kosong.",
        py_fn_name="find_max",
        py_cases=(([3, 9, 2, 7], 9), ([], 0)),
    ),
    CodeEvalPrompt(
        "py_palindrome_id",
        "python",
        "id",
        "# Language: python\ndef is_palindrome(text: str) -> bool:\n    ",
        "Buat fungsi Python `is_palindrome(text: str) -> bool` untuk mengecek apakah string adalah palindrom (abaikan huruf besar/kecil dan spasi).",
        py_fn_name="is_palindrome",
        py_cases=(("Level", True), ("hello", False)),
    ),
    CodeEvalPrompt(
        "py_average_id",
        "python",
        "id",
        "# Language: python\ndef average(nums: list[float]) -> float:\n    ",
        "Buat fungsi Python `average(nums: list[float]) -> float` yang mengembalikan rata-rata angka, atau `0.0` jika kosong.",
        py_fn_name="average",
        py_cases=(([2.0, 4.0, 6.0], 4.0), ([], 0.0)),
    ),
    # --- JavaScript (3 EN + 3 ID) ---
    CodeEvalPrompt(
        "js_unique_en",
        "javascript",
        "en",
        "// Language: javascript\nfunction uniqueItems(items) {\n  ",
        "Write a JavaScript function `uniqueItems(items)` that removes duplicate values while keeping order.",
    ),
    CodeEvalPrompt(
        "js_chunk_en",
        "javascript",
        "en",
        "// Language: javascript\nfunction chunkArray(items, size) {\n  ",
        "Write a JavaScript function `chunkArray(items, size)` to split an array into chunks of length `size`.",
    ),
    CodeEvalPrompt(
        "js_sort_en",
        "javascript",
        "en",
        "// Language: javascript\nfunction sortAscending(nums) {\n  ",
        "Write a JavaScript function `sortAscending(nums)` that returns a new array of numbers sorted ascending.",
    ),
    CodeEvalPrompt(
        "js_filter_id",
        "javascript",
        "id",
        "// Language: javascript\nfunction filterAbove(items, threshold) {\n  ",
        "Buat fungsi JavaScript `filterAbove(items, threshold)` yang menyaring objek dengan `item.value >= threshold`.",
    ),
    CodeEvalPrompt(
        "js_group_id",
        "javascript",
        "id",
        "// Language: javascript\nfunction groupBy(items, key) {\n  ",
        "Buat fungsi JavaScript `groupBy(items, key)` untuk mengelompokkan array objek berdasarkan properti `key`.",
    ),
    CodeEvalPrompt(
        "js_countdown_id",
        "javascript",
        "id",
        "// Language: javascript\nfunction countdown(n) {\n  ",
        "Buat fungsi JavaScript `countdown(n)` yang mengembalikan array angka hitung mundur dari `n` sampai `0`.",
    ),
    # --- TypeScript (3 EN + 3 ID) ---
    CodeEvalPrompt(
        "ts_result_en",
        "typescript",
        "en",
        "// Language: typescript\ntype Result<T, E = string> =\n  ",
        "Write a generic TypeScript `Result<T, E>` union type and a `safeDivide(a: number, b: number)` function.",
    ),
    CodeEvalPrompt(
        "ts_stack_en",
        "typescript",
        "en",
        "// Language: typescript\nclass Stack<T> {\n  ",
        "Write a generic TypeScript `Stack<T>` class with `push`, `pop`, and `size`.",
    ),
    CodeEvalPrompt(
        "ts_pick_en",
        "typescript",
        "en",
        "// Language: typescript\nfunction pick<T extends object, K extends keyof T>(\n  ",
        "Write a generic TypeScript `pick` function that returns a new object with only the selected keys.",
    ),
    CodeEvalPrompt(
        "ts_partition_id",
        "typescript",
        "id",
        "// Language: typescript\nfunction partition<T>(items: readonly T[], predicate: (item: T) => boolean): [T[], T[]] {\n  ",
        "Buat fungsi generik TypeScript `partition<T>` yang memisahkan array menjadi dua grup `[cocok, sisanya]`.",
    ),
    CodeEvalPrompt(
        "ts_filter_id",
        "typescript",
        "id",
        "// Language: typescript\ninterface RecordItem {\n  id: number;\n  ",
        "Buat interface TypeScript untuk data item beserta fungsi filter berdasarkan nilai minimum.",
    ),
    CodeEvalPrompt(
        "ts_error_id",
        "typescript",
        "id",
        "// Language: typescript\nfunction getErrorMessage(err: unknown): string {\n  ",
        "Buat fungsi TypeScript `getErrorMessage(err: unknown): string` yang aman di strict mode.",
    ),
    # --- SQL (3 EN + 3 ID) ---
    CodeEvalPrompt(
        "sql_group_en",
        "sql",
        "en",
        "-- Language: sql\nSELECT\n    category,\n    ",
        "Write a SQL query to count items and compute average price per category for categories with more than 3 items.",
    ),
    CodeEvalPrompt(
        "sql_left_join_en",
        "sql",
        "en",
        "-- Language: sql\nSELECT\n    c.customer_id,\n    ",
        "Write a SQL query using `LEFT JOIN` to find customers who have never placed an order.",
    ),
    CodeEvalPrompt(
        "sql_window_en",
        "sql",
        "en",
        "-- Language: sql\nWITH ranked AS (\n    SELECT\n        ",
        "Write a SQL query using `ROW_NUMBER()` in a CTE to select the top 2 rows per category ordered by amount descending.",
    ),
    CodeEvalPrompt(
        "sql_null_id",
        "sql",
        "id",
        "-- Language: sql\nSELECT\n    task_id,\n    ",
        "Buat kueri SQL untuk menampilkan semua baris dari tabel `tasks` yang belum memiliki `assignee_id` (`IS NULL`).",
    ),
    CodeEvalPrompt(
        "sql_case_id",
        "sql",
        "id",
        "-- Language: sql\nSELECT\n    CASE\n        ",
        "Buat kueri SQL memakai `CASE WHEN` untuk mengelompokkan skor ke kategori tinggi, sedang, dan rendah.",
    ),
    CodeEvalPrompt(
        "sql_sum_id",
        "sql",
        "id",
        "-- Language: sql\nSELECT\n    category,\n    SUM(",
        "Buat kueri SQL untuk menjumlahkan total nilai per kategori dan mengurutkan dari yang terbesar.",
    ),
)


@torch.no_grad()
def evaluate_per_language_perplexity(
    model: MiniLLM,
    tokenizer: BPETokenizer,
    val_jsonl: str | Path,
    device: torch.device,
    max_per_lang: int = 80,
) -> dict[str, float]:
    """Compute token-weighted validation perplexity per language with safe long-doc chunking."""
    model.eval()
    max_ctx = model.config.max_seq_len
    nll_sums: dict[str, float] = {lang: 0.0 for lang in SUPPORTED_LANGUAGES}
    tok_counts: dict[str, int] = {lang: 0 for lang in SUPPORTED_LANGUAGES}
    doc_counts: dict[str, int] = {lang: 0 for lang in SUPPORTED_LANGUAGES}

    with Path(val_jsonl).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            lang = str(row.get("language", "")).lower()
            text = str(row.get("text", ""))
            if lang not in nll_sums or not text or doc_counts[lang] >= max_per_lang:
                continue

            ids = [BOS_ID, *tokenizer.encode(text, allow_special=False), EOS_ID]
            if len(ids) < 2:
                continue
            doc_counts[lang] += 1

            # Chunk documents exceeding max_seq_len cleanly
            for start in range(0, len(ids) - 1, max_ctx):
                chunk = ids[start : start + max_ctx + 1]
                if len(chunk) < 2:
                    break
                x = torch.tensor([chunk[:-1]], dtype=torch.long, device=device)
                y = torch.tensor([chunk[1:]], dtype=torch.long, device=device)
                logits = model(x).logits
                loss_sum = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    y.reshape(-1),
                    reduction="sum",
                )
                nll_sums[lang] += float(loss_sum.item())
                tok_counts[lang] += len(chunk) - 1

    results: dict[str, float] = {}
    for lang in SUPPORTED_LANGUAGES:
        if tok_counts[lang] > 0:
            avg_nll = nll_sums[lang] / tok_counts[lang]
            results[lang] = round(math.exp(min(20.0, avg_nll)), 3)
    return results


def evaluate_code_checkpoint(
    checkpoint_path: str | Path,
    val_file: str | Path | None = None,
    fim_file: str | Path | None = None,
    device_name: str = "cpu",
    prompt_mode: str = "auto",
    max_val_per_lang: int = 80,
    max_fim_samples: int = 40,
    max_new_tokens: int = 160,
) -> dict[str, Any]:
    """Run full automated code evaluation on a checkpoint (base, SFT, or INT8)."""
    device = resolve_device(device_name)
    loaded = load_checkpoint(checkpoint_path, device=device)
    model = loaded.model.eval()
    tok = loaded.tokenizer

    resolved_mode = prompt_mode.lower().strip()
    if resolved_mode == "auto":
        resolved_mode = "chat" if loaded.stage == "sft" else "base"

    sys_prompt = resolve_system_prompt(None, loaded.system_prompt, tok)

    # 1. Per-language validation perplexity
    per_lang_ppl: dict[str, float] = {}
    if val_file is not None and Path(val_file).exists():
        per_lang_ppl = evaluate_per_language_perplexity(
            model, tok, val_file, device=device, max_per_lang=max_val_per_lang
        )

    # 2. 24 dual-mode coding prompts
    lang_struct_pass: dict[str, int] = {lang: 0 for lang in SUPPORTED_LANGUAGES}
    lang_total: dict[str, int] = {lang: 0 for lang in SUPPORTED_LANGUAGES}
    py_ast_pass = 0
    py_func_pass = 0
    py_total = 0

    for idx, item in enumerate(EVAL_PROMPTS):
        lang_total[item.language] += 1
        if resolved_mode == "chat":
            prompt_ids = format_chat_prompt_ids(tok, [], item.chat_prompt, system_prompt=sys_prompt)
            res = generate_tokens(
                model,
                tok,
                prompt_ids,
                max_new_tokens=max_new_tokens,
                temperature=0.2,
                top_k=20,
                top_p=0.9,
                stop_ids=(EOT_ID, EOS_ID),
                device=device,
                seed=100 + idx,
            )
            candidate_code = extract_code_block(res.text, item.language)
        else:
            res = generate_completion(
                model,
                tok,
                item.base_prefix,
                max_new_tokens=max_new_tokens,
                temperature=0.2,
                top_k=20,
                top_p=0.9,
                device=device,
                seed=100 + idx,
                add_bos=True,
            )
            candidate_code = item.base_prefix + res.text

        struct_ok, _ = check_code_structure(candidate_code, item.language)
        if struct_ok:
            lang_struct_pass[item.language] += 1

        if item.language == "python":
            py_total += 1
            try:
                ast.parse(candidate_code)
                py_ast_pass += 1
            except SyntaxError:
                pass
            if item.py_fn_name and item.py_cases:
                # Fix case tuple shape: each py_case is (*args_list, expected) or (args_list, expected)
                formatted_cases: list[tuple[list[Any], Any]] = []
                for case in item.py_cases:
                    if len(case) == 2:
                        formatted_cases.append(([case[0]], case[1]))
                    else:
                        formatted_cases.append((list(case[:-1]), case[-1]))
                func_ok, _ = run_python_sandbox_tests(candidate_code, item.py_fn_name, formatted_cases)
                if func_ok:
                    py_func_pass += 1

    # 3. Held-out FIM evaluation (skipped cleanly on v1 non-FIM tokenizers)
    fim_summary: dict[str, Any] = {"skipped": False}
    if not tok.has_fim_tokens:
        fim_summary = {"skipped": True, "reason": "v1 tokenizer without FIM special tokens"}
    elif fim_file is not None and Path(fim_file).exists():
        fim_rows = [
            json.loads(line) for line in Path(fim_file).read_text(encoding="utf-8").splitlines() if line.strip()
        ]
        # Take balanced subset across 4 languages
        by_lang: dict[str, list[dict[str, Any]]] = {lang: [] for lang in SUPPORTED_LANGUAGES}
        for row in fim_rows:
            lg = str(row.get("language", "")).lower()
            if lg in by_lang:
                by_lang[lg].append(row)
        per_lang_cap = max(1, max_fim_samples // len(SUPPORTED_LANGUAGES))
        selected: list[dict[str, Any]] = []
        for lang in SUPPORTED_LANGUAGES:
            selected.extend(by_lang[lang][:per_lang_cap])

        fim_non_empty = 0
        fim_line_match = 0
        fim_struct_ok = 0
        fim_py_ast_ok = 0
        fim_py_total = 0

        for idx, row in enumerate(selected):
            prefix = str(row["prefix"])
            suffix = str(row["suffix"])
            expected_mid = str(row["middle"])
            lang = str(row["language"]).lower()
            res = generate_fim(
                model,
                tok,
                prefix=prefix,
                suffix=suffix,
                max_new_tokens=96,
                temperature=0.0,
                device=device,
                seed=200 + idx,
            )
            gen_mid = res.text
            if gen_mid.strip():
                fim_non_empty += 1
            exp_first = expected_mid.strip().splitlines()[0].strip() if expected_mid.strip() else ""
            gen_first = gen_mid.strip().splitlines()[0].strip() if gen_mid.strip() else ""
            if exp_first and gen_first == exp_first:
                fim_line_match += 1

            reconstructed = prefix + gen_mid + suffix
            ok_s, _ = check_code_structure(reconstructed, lang)
            if ok_s:
                fim_struct_ok += 1
            if lang == "python":
                fim_py_total += 1
                try:
                    ast.parse(reconstructed)
                    fim_py_ast_ok += 1
                except SyntaxError:
                    pass

        fim_summary = {
            "skipped": False,
            "samples": len(selected),
            "non_empty": fim_non_empty,
            "first_line_exact": fim_line_match,
            "reconstructed_struct_ok": fim_struct_ok,
            "python_ast_ok": fim_py_ast_ok,
            "python_total": fim_py_total,
        }
    else:
        fim_summary = {"skipped": True, "reason": "no --fim-file provided"}

    return {
        "checkpoint": str(checkpoint_path),
        "stage": loaded.stage,
        "quantization": loaded.quantization,
        "prompt_mode": resolved_mode,
        "device": device.type,
        "per_language_ppl": per_lang_ppl,
        "generation": {
            "by_language_struct": {
                lang: {"passed": lang_struct_pass[lang], "total": lang_total[lang]}
                for lang in SUPPORTED_LANGUAGES
            },
            "total_struct_passed": sum(lang_struct_pass.values()),
            "total_prompts": sum(lang_total.values()),
            "python_ast_passed": py_ast_pass,
            "python_func_passed": py_func_pass,
            "python_total": py_total,
        },
        "fim": fim_summary,
    }


def format_eval_code_report(report: dict[str, Any]) -> str:
    """Render a concise pure-ASCII scorecard for `mini-llm eval-code`."""
    lines = [
        f"WHYPHY-LLM Code Evaluation ({report['stage']} | {report['quantization']} | mode={report['prompt_mode']} | device={report['device']})",
        f"  Checkpoint: {report['checkpoint']}",
        "",
        f"  {'Language':<12} | {'Val PPL':>9} | {'Struct Pass':>12}",
        "  " + "-" * 41,
    ]
    ppl_map = report.get("per_language_ppl", {})
    by_lang = report["generation"]["by_language_struct"]
    for lang in SUPPORTED_LANGUAGES:
        ppl_str = f"{ppl_map[lang]:9.3f}" if lang in ppl_map else f"{'n/a':>9}"
        st = by_lang[lang]
        pct = 100.0 * st["passed"] / max(1, st["total"])
        lines.append(f"  {lang:<12} | {ppl_str} | {st['passed']:>2}/{st['total']:<2} ({pct:5.1f}%)")

    gen = report["generation"]
    tot_pct = 100.0 * gen["total_struct_passed"] / max(1, gen["total_prompts"])
    lines.append("  " + "-" * 41)
    lines.append(
        f"  Overall Struct : {gen['total_struct_passed']}/{gen['total_prompts']} ({tot_pct:.1f}%) | "
        f"Python AST: {gen['python_ast_passed']}/{gen['python_total']} | "
        f"Python Sandbox Tests: {gen['python_func_passed']}/{gen['python_total']}"
    )

    fim = report["fim"]
    if fim.get("skipped"):
        lines.append(f"  FIM Eval       : skipped ({fim.get('reason', 'n/a')})")
    else:
        n = max(1, fim["samples"])
        lines.append(
            f"  FIM Eval ({fim['samples']}): non_empty={fim['non_empty']}/{fim['samples']} | "
            f"1st_line_exact={fim['first_line_exact']}/{fim['samples']} ({100.0 * fim['first_line_exact'] / n:.1f}%) | "
            f"struct_ok={fim['reconstructed_struct_ok']}/{fim['samples']} | "
            f"py_ast={fim['python_ast_ok']}/{fim['python_total']}"
        )
    return "\n".join(lines)

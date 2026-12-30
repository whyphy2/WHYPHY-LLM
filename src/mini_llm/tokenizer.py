"""Byte-Level BPE tokenizer written from scratch in pure Python (v1 + v2 Code/FIM).

Token ID layout (non-overlapping, zero <unk> for any UTF-8 text):
  v1 mode (7 special tokens, backward-compatible with Proyek 1 checkpoints):
    0..6               : Fixed special control tokens
    7..262             : 256 raw UTF-8 byte values (token_id = byte + 7)
    263..vocab_size-1  : Learned BPE merge tokens

  code mode (10 special tokens, Proyek 2 FIM + Code-Aware pre-tokenization):
    0..6               : Identical 7 core control tokens
    7..9               : <|fim_prefix|>, <|fim_suffix|>, <|fim_middle|>
    10..265            : 256 raw UTF-8 byte values (token_id = byte + 10)
    266..vocab_size-1  : Learned BPE merge tokens
"""

from __future__ import annotations

import heapq
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence

# v1 module-level constants preserved for full backward compatibility
SPECIAL_TOKENS: tuple[str, ...] = (
    "<|pad|>",
    "<|bos|>",
    "<|eos|>",
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
    "<|eot|>",
)

FIM_SPECIAL_TOKENS: tuple[str, ...] = (
    "<|fim_prefix|>",
    "<|fim_suffix|>",
    "<|fim_middle|>",
)

CODE_SPECIAL_TOKENS: tuple[str, ...] = SPECIAL_TOKENS + FIM_SPECIAL_TOKENS

PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
SYSTEM_ID = 3
USER_ID = 4
ASSISTANT_ID = 5
EOT_ID = 6

FIM_PREFIX_ID = 7
FIM_SUFFIX_ID = 8
FIM_MIDDLE_ID = 9

SPECIAL_TOKEN_TO_ID: dict[str, int] = {tok: idx for idx, tok in enumerate(SPECIAL_TOKENS)}
ID_TO_SPECIAL_TOKEN: dict[int, str] = {idx: tok for idx, tok in enumerate(SPECIAL_TOKENS)}

BYTE_OFFSET = len(SPECIAL_TOKENS)  # 7 (v1)
MERGE_OFFSET = BYTE_OFFSET + 256  # 263 (v1)

CODE_BYTE_OFFSET = len(CODE_SPECIAL_TOKENS)  # 10 (v2 code)
CODE_MERGE_OFFSET = CODE_BYTE_OFFSET + 256  # 266 (v2 code)

# Partition-complete pre-tokenizers: "".join(pattern.findall(s)) == s for all UTF-8 strings.
PRETOKEN_PATTERN = re.compile(r" ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\n+|[^\S\n]+")
CODE_PRETOKEN_PATTERN = re.compile(r" ?[A-Za-z_]+| ?[0-9]{1,3}| ?[^\sA-Za-z0-9_]+|\n+|[^\S\n]+")
SPECIAL_SPLIT_PATTERN = re.compile("(" + "|".join(re.escape(tok) for tok in SPECIAL_TOKENS) + ")")

PRETOKEN_MODES: dict[str, re.Pattern[str]] = {
    "v1": PRETOKEN_PATTERN,
    "code": CODE_PRETOKEN_PATTERN,
}


def _apply_merge_to_seq(seq: tuple[int, ...], pair: tuple[int, int], new_id: int) -> tuple[int, ...]:
    """Replace all non-overlapping occurrences of `pair` in `seq` with `new_id`."""
    a, b = pair
    out: list[int] = []
    i = 0
    n = len(seq)
    while i < n:
        if i + 1 < n and seq[i] == a and seq[i + 1] == b:
            out.append(new_id)
            i += 2
        else:
            out.append(seq[i])
            i += 1
    return tuple(out)


class BPETokenizer:
    """Deterministic Byte-Level BPE tokenizer supporting both v1 and v2 Code/FIM schemas."""

    def __init__(
        self,
        merges: Sequence[tuple[int, int]] | None = None,
        special_tokens: Sequence[str] | None = None,
        pretoken_mode: str = "v1",
    ) -> None:
        if pretoken_mode not in PRETOKEN_MODES:
            raise ValueError(f"Unsupported pretoken_mode '{pretoken_mode}'. Choose from: {sorted(PRETOKEN_MODES)}")

        if special_tokens is None:
            resolved_specials = CODE_SPECIAL_TOKENS if pretoken_mode == "code" else SPECIAL_TOKENS
        else:
            resolved_specials = tuple(special_tokens)

        if resolved_specials not in {SPECIAL_TOKENS, CODE_SPECIAL_TOKENS}:
            raise ValueError(
                f"Incompatible special_tokens: expected v1 ({len(SPECIAL_TOKENS)}) or "
                f"code ({len(CODE_SPECIAL_TOKENS)}), got {resolved_specials}"
            )
        if pretoken_mode == "code" and resolved_specials != CODE_SPECIAL_TOKENS:
            raise ValueError("pretoken_mode='code' requires CODE_SPECIAL_TOKENS (including FIM tokens)")

        self.pretoken_mode = pretoken_mode
        self.special_tokens: tuple[str, ...] = resolved_specials
        self.special_to_id: dict[str, int] = {tok: idx for idx, tok in enumerate(self.special_tokens)}
        self.id_to_special: dict[int, str] = {idx: tok for idx, tok in enumerate(self.special_tokens)}
        self.byte_offset = len(self.special_tokens)
        self.merge_offset = self.byte_offset + 256
        self._pretoken_pattern = PRETOKEN_MODES[pretoken_mode]
        self._special_split_pattern = re.compile(
            "(" + "|".join(re.escape(tok) for tok in self.special_tokens) + ")"
        )

        self.merges: list[tuple[int, int]] = [(int(a), int(b)) for (a, b) in (merges or [])]
        self._merge_ranks: dict[tuple[int, int], int] = {}
        self._pair_to_id: dict[tuple[int, int], int] = {}
        self._id_to_bytes: dict[int, bytes] = {self.byte_offset + b: bytes([b]) for b in range(256)}
        self._encode_cache: dict[str, tuple[int, ...]] = {}
        self._max_cache_size = 100_000

        for rank, pair in enumerate(self.merges):
            new_id = self.merge_offset + rank
            a, b = pair
            self._merge_ranks[pair] = rank
            self._pair_to_id[pair] = new_id
            self._id_to_bytes[new_id] = self._id_to_bytes[a] + self._id_to_bytes[b]

    @property
    def vocab_size(self) -> int:
        return self.merge_offset + len(self.merges)

    @property
    def has_fim_tokens(self) -> bool:
        return all(tok in self.special_to_id for tok in FIM_SPECIAL_TOKENS)

    @property
    def fim_prefix_id(self) -> int:
        if not self.has_fim_tokens:
            raise ValueError("Tokenizer does not have FIM special tokens (retrain with mode='code').")
        return self.special_to_id["<|fim_prefix|>"]

    @property
    def fim_suffix_id(self) -> int:
        if not self.has_fim_tokens:
            raise ValueError("Tokenizer does not have FIM special tokens (retrain with mode='code').")
        return self.special_to_id["<|fim_suffix|>"]

    @property
    def fim_middle_id(self) -> int:
        if not self.has_fim_tokens:
            raise ValueError("Tokenizer does not have FIM special tokens (retrain with mode='code').")
        return self.special_to_id["<|fim_middle|>"]

    @property
    def pad_id(self) -> int:
        return PAD_ID

    @property
    def bos_id(self) -> int:
        return BOS_ID

    @property
    def eos_id(self) -> int:
        return EOS_ID

    @property
    def eot_id(self) -> int:
        return EOT_ID

    @classmethod
    def train(
        cls,
        texts: Iterable[str],
        vocab_size: int = 4096,
        max_chars: int = 12_000_000,
        seed: int = 42,
        mode: str = "v1",
    ) -> BPETokenizer:
        """Train a deterministic Byte-Level BPE tokenizer using a lazy max-heap.

        Heap key `(-count, a, b)` produces identical deterministic tie-breaking
        (highest count, then lexicographically smallest `(a, b)`) while scaling
        cleanly to 8,192+ tokens on multi-language code in seconds.
        """
        if mode not in PRETOKEN_MODES:
            raise ValueError(f"Unsupported mode '{mode}'. Choose from: {sorted(PRETOKEN_MODES)}")

        specials = CODE_SPECIAL_TOKENS if mode == "code" else SPECIAL_TOKENS
        byte_offset = len(specials)
        merge_offset = byte_offset + 256
        pretoken_pattern = PRETOKEN_MODES[mode]

        if vocab_size <= merge_offset:
            raise ValueError(f"vocab_size must be > {merge_offset} for mode='{mode}', got {vocab_size}")

        rng = random.Random(seed)
        collected: list[str] = []
        total_chars = 0
        for text in texts:
            if not text:
                continue
            collected.append(text)
            total_chars += len(text)
            if total_chars >= max_chars:
                break

        rng.shuffle(collected)

        chunk_str_counts: Counter[str] = Counter()
        for text in collected:
            chunk_str_counts.update(pretoken_pattern.findall(text))

        words: list[tuple[int, ...]] = []
        freqs: list[int] = []
        for chunk, freq in sorted(chunk_str_counts.items()):
            token_seq = tuple(b + byte_offset for b in chunk.encode("utf-8"))
            if len(token_seq) >= 2:
                words.append(token_seq)
                freqs.append(freq)

        pair_counts: dict[tuple[int, int], int] = defaultdict(int)
        pair_to_words: dict[tuple[int, int], set[int]] = defaultdict(set)

        for idx, seq in enumerate(words):
            f = freqs[idx]
            for i in range(len(seq) - 1):
                pair = (seq[i], seq[i + 1])
                pair_counts[pair] += f
                pair_to_words[pair].add(idx)

        # Build lazy max-heap: (-count, a, b)
        heap: list[tuple[int, int, int]] = [
            (-cnt, pair[0], pair[1]) for pair, cnt in pair_counts.items() if cnt >= 2
        ]
        heapq.heapify(heap)

        target_merges = vocab_size - merge_offset
        merges: list[tuple[int, int]] = []

        for rank in range(target_merges):
            best_pair: tuple[int, int] | None = None
            while heap:
                neg_cnt, a, b = heapq.heappop(heap)
                actual = pair_counts.get((a, b), 0)
                if actual >= 2 and -neg_cnt == actual:
                    best_pair = (a, b)
                    break

            if best_pair is None:
                break

            new_id = merge_offset + rank
            merges.append(best_pair)

            affected_indices = list(pair_to_words.pop(best_pair, ()))
            pair_counts.pop(best_pair, None)
            dirty_pairs: set[tuple[int, int]] = set()

            for idx in affected_indices:
                old_seq = words[idx]
                f = freqs[idx]
                for i in range(len(old_seq) - 1):
                    p = (old_seq[i], old_seq[i + 1])
                    if p != best_pair:
                        new_count = pair_counts.get(p, 0) - f
                        if new_count <= 0:
                            pair_counts.pop(p, None)
                        else:
                            pair_counts[p] = new_count
                            dirty_pairs.add(p)
                        s = pair_to_words.get(p)
                        if s is not None:
                            s.discard(idx)

                new_seq = _apply_merge_to_seq(old_seq, best_pair, new_id)
                words[idx] = new_seq

                for i in range(len(new_seq) - 1):
                    p = (new_seq[i], new_seq[i + 1])
                    pair_counts[p] += f
                    pair_to_words[p].add(idx)
                    dirty_pairs.add(p)

            # Push updated counts (both increases and decreases >= 2) into the lazy heap
            for p in dirty_pairs:
                cnt = pair_counts.get(p, 0)
                if cnt >= 2:
                    heapq.heappush(heap, (-cnt, p[0], p[1]))

        return cls(merges=merges, special_tokens=specials, pretoken_mode=mode)

    def _encode_chunk(self, chunk: str) -> tuple[int, ...]:
        cached = self._encode_cache.get(chunk)
        if cached is not None:
            return cached

        seq: list[int] = [b + self.byte_offset for b in chunk.encode("utf-8")]
        if len(seq) >= 2 and self._merge_ranks:
            while len(seq) >= 2:
                best_pair: tuple[int, int] | None = None
                best_rank: int | None = None
                for i in range(len(seq) - 1):
                    pair = (seq[i], seq[i + 1])
                    rank = self._merge_ranks.get(pair)
                    if rank is not None and (best_rank is None or rank < best_rank):
                        best_rank = rank
                        best_pair = pair
                if best_pair is None:
                    break
                new_id = self._pair_to_id[best_pair]
                a, b = best_pair
                merged: list[int] = []
                i = 0
                n = len(seq)
                while i < n:
                    if i + 1 < n and seq[i] == a and seq[i + 1] == b:
                        merged.append(new_id)
                        i += 2
                    else:
                        merged.append(seq[i])
                        i += 1
                seq = merged

        result = tuple(seq)
        if len(self._encode_cache) < self._max_cache_size:
            self._encode_cache[chunk] = result
        return result

    def _encode_plain(self, text: str) -> list[int]:
        ids: list[int] = []
        for chunk in self._pretoken_pattern.findall(text):
            ids.extend(self._encode_chunk(chunk))
        return ids

    def encode(self, text: str, allow_special: bool = False) -> list[int]:
        """Encode a string into token IDs (`allow_special=False` prevents control token injection)."""
        if not text:
            return []
        if not allow_special:
            return self._encode_plain(text)

        ids: list[int] = []
        for part in self._special_split_pattern.split(text):
            if not part:
                continue
            special_id = self.special_to_id.get(part)
            if special_id is not None:
                ids.append(special_id)
            else:
                ids.extend(self._encode_plain(part))
        return ids

    def decode(self, ids: Sequence[int], skip_special: bool = False) -> str:
        """Decode token IDs back into a UTF-8 string."""
        parts: list[str] = []
        byte_buf = bytearray()

        for raw_id in ids:
            tid = int(raw_id)
            if tid in self.id_to_special:
                if byte_buf:
                    parts.append(byte_buf.decode("utf-8", errors="replace"))
                    byte_buf.clear()
                if not skip_special:
                    parts.append(self.id_to_special[tid])
            elif tid in self._id_to_bytes:
                byte_buf.extend(self._id_to_bytes[tid])
            else:
                raise ValueError(f"Unknown token ID {tid} (vocab_size={self.vocab_size})")

        if byte_buf:
            parts.append(byte_buf.decode("utf-8", errors="replace"))
        return "".join(parts)

    def token_display(self, token_id: int) -> str:
        """Human-readable representation of a single token ID for CLI inspection."""
        tid = int(token_id)
        if tid in self.id_to_special:
            return self.id_to_special[tid]
        raw = self._id_to_bytes.get(tid)
        if raw is None:
            return f"<invalid:{tid}>"
        text = raw.decode("utf-8", errors="replace")
        return repr(text)

    def inspect_tokens(self, text: str, allow_special: bool = False) -> list[tuple[int, str, int]]:
        """Return list of (token_id, display_piece, byte_len) for a text string."""
        ids = self.encode(text, allow_special=allow_special)
        out: list[tuple[int, str, int]] = []
        for tid in ids:
            byte_len = 0 if tid in self.id_to_special else len(self._id_to_bytes[tid])
            out.append((tid, self.token_display(tid), byte_len))
        return out

    def to_dict(self) -> dict[str, Any]:
        """Serialize to plain primitives (safe for JSON and torch.load(weights_only=True))."""
        payload: dict[str, Any] = {
            "vocab_size": self.vocab_size,
            "special_tokens": list(self.special_tokens),
            "merges": [[a, b] for (a, b) in self.merges],
        }
        if self.pretoken_mode != "v1":
            payload["pretoken_mode"] = self.pretoken_mode
        return payload

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BPETokenizer:
        specials = tuple(data.get("special_tokens", SPECIAL_TOKENS))
        default_mode = "code" if specials == CODE_SPECIAL_TOKENS else "v1"
        mode = str(data.get("pretoken_mode", default_mode))
        merges = [(int(pair[0]), int(pair[1])) for pair in data.get("merges", [])]
        return cls(merges=merges, special_tokens=specials, pretoken_mode=mode)

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str | Path) -> BPETokenizer:
        with Path(path).open("r", encoding="utf-8") as f:
            data = json.load(f)
        return cls.from_dict(data)

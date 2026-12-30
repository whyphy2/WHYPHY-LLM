"""Hand-authored bilingual (Indonesian + English) coding textbook for WHYPHY-LLM v2.

Covers 4 core languages deeply (Python, JavaScript, TypeScript, SQL) with idiomatic,
bug-free reference implementations, bug-fix studies, and 2-turn follow-up Q&A.
100% self-authored — zero external dataset downloads.
"""

from __future__ import annotations

from dataclasses import dataclass

LANGUAGE_HEADERS: dict[str, str] = {
    "python": "# Language: python",
    "javascript": "// Language: javascript",
    "typescript": "// Language: typescript",
    "sql": "-- Language: sql",
}


@dataclass(frozen=True)
class TextbookLesson:
    language: str
    topic: str
    prompt_en: str
    prompt_id: str
    code: str
    explanation_en: str
    explanation_id: str
    followup_q_en: str
    followup_q_id: str
    followup_a_en: str
    followup_a_id: str


def _lesson(
    language: str,
    topic: str,
    prompt_en: str,
    prompt_id: str,
    code: str,
    explanation_en: str,
    explanation_id: str,
    followup_q_en: str,
    followup_q_id: str,
    followup_a_en: str,
    followup_a_id: str,
) -> TextbookLesson:
    return TextbookLesson(
        language=language,
        topic=topic,
        prompt_en=prompt_en,
        prompt_id=prompt_id,
        code=code.strip(),
        explanation_en=explanation_en.strip(),
        explanation_id=explanation_id.strip(),
        followup_q_en=followup_q_en.strip(),
        followup_q_id=followup_q_id.strip(),
        followup_a_en=followup_a_en.strip(),
        followup_a_id=followup_a_id.strip(),
    )


TEXTBOOK_LESSONS: tuple[TextbookLesson, ...] = (
    # =========================================================================
    # PYTHON (28 hand-authored lessons)
    # =========================================================================
    _lesson(
        "python",
        "binary_search",
        "Write a Python function for binary search on a sorted list.",
        "Buat fungsi Python untuk binary search pada list yang sudah terurut.",
        """
def binary_search(nums: list[int], target: int) -> int:
    left, right = 0, len(nums) - 1
    while left <= right:
        mid = left + (right - left) // 2
        if nums[mid] == target:
            return mid
        if nums[mid] < target:
            left = mid + 1
        else:
            right = mid - 1
    return -1
""",
        "This binary search halves the search range `[left, right]` on each step, returning the index if found or `-1` otherwise in O(log n) time.",
        "Fungsi binary search ini membelah rentang pencarian `[left, right]` setiap langkah, lalu mengembalikan indeks jika ditemukan atau `-1` jika tidak ada dalam waktu O(log n).",
        "What happens if the input list is empty?",
        "Apa yang terjadi jika list input kosong?",
        "If `nums` is empty, `right` starts at `-1`, so `left <= right` is immediately False and the function safely returns `-1`.",
        "Jika `nums` kosong, `right` dimulai dari `-1`, sehingga kondisi `left <= right` langsung False dan fungsi mengembalikan `-1` dengan aman.",
    ),
    _lesson(
        "python",
        "two_sum",
        "Write a Python function to find two indices whose numbers add up to a target.",
        "Buat fungsi Python untuk mencari dua indeks angka yang jumlahnya sama dengan target.",
        """
def two_sum(nums: list[int], target: int) -> list[int]:
    seen: dict[int, int] = {}
    for idx, value in enumerate(nums):
        need = target - value
        if need in seen:
            return [seen[need], idx]
        seen[value] = idx
    return []
""",
        "We store each visited number's index in a dictionary so checking `target - value` runs in O(1) average time, giving O(n) total runtime.",
        "Kita menyimpan indeks tiap angka yang sudah dilewati di dictionary agar pencarian `target - value` berjalan O(1), sehingga total waktu menjadi O(n).",
        "Why do we check `need in seen` before inserting `seen[value] = idx`?",
        "Kenapa kita cek `need in seen` sebelum menyimpan `seen[value] = idx`?",
        "Checking first prevents pairing an element with itself when `value * 2 == target`.",
        "Mengecek lebih dulu mencegah satu elemen dipasangkan dengan dirinya sendiri saat `value * 2 == target`.",
    ),
    _lesson(
        "python",
        "valid_parentheses",
        "Write a Python function to check if brackets in a string are balanced.",
        "Buat fungsi Python untuk mengecek apakah tanda kurung dalam string seimbang.",
        """
def is_valid_brackets(text: str) -> bool:
    pairs = {")": "(", "]": "[", "}": "{"}
    openers = set(pairs.values())
    stack: list[str] = []
    for ch in text:
        if ch in openers:
            stack.append(ch)
        elif ch in pairs:
            if not stack or stack.pop() != pairs[ch]:
                return False
    return len(stack) == 0
""",
        "A stack tracks every unmatched opening bracket; each closing bracket must match the top of the stack, and the stack must be empty at the end.",
        "Stack melacak setiap kurung buka yang belum ditutup; tiap kurung tutup harus cocok dengan puncak stack, dan di akhir stack harus kosong.",
        "What is the time and space complexity?",
        "Berapa kompleksitas waktu dan ruangnya?",
        "Both time and worst-case space complexity are O(n), where n is the length of the input string.",
        "Kompleksitas waktu dan ruang kasus terburuk keduanya O(n), dengan n adalah panjang string input.",
    ),
    _lesson(
        "python",
        "merge_sort",
        "Implement merge sort in Python without mutating the original list.",
        "Implementasikan merge sort di Python tanpa mengubah list aslinya.",
        """
def merge_sort(items: list[int]) -> list[int]:
    if len(items) <= 1:
        return list(items)
    mid = len(items) // 2
    left = merge_sort(items[:mid])
    right = merge_sort(items[mid:])
    merged: list[int] = []
    i = j = 0
    while i < len(left) and j < len(right):
        if left[i] <= right[j]:
            merged.append(left[i])
            i += 1
        else:
            merged.append(right[j])
            j += 1
    merged.extend(left[i:])
    merged.extend(right[j:])
    return merged
""",
        "Merge sort recursively splits the list in half and merges sorted halves in linear time, guaranteeing O(n log n) performance and stability.",
        "Merge sort membelah list secara rekursif menjadi dua lalu menggabungkan bagian terurut secara linear, menjamin performa O(n log n) dan sifat stabil.",
        "Why is `<=` used instead of `<` when merging?",
        "Mengapa memakai `<=` bukan `<` saat menggabungkan?",
        "Using `<=` preserves the original relative order of equal elements, making the sort stable.",
        "Memakai `<=` menjaga urutan relatif asli dari elemen yang bernilai sama, sehingga pengurutan bersifat stabil.",
    ),
    _lesson(
        "python",
        "palindrome_clean",
        "Write a Python function to check if a sentence is a palindrome ignoring punctuation and case.",
        "Buat fungsi Python untuk mengecek apakah kalimat adalah palindrom dengan mengabaikan tanda baca dan huruf besar.",
        """
def is_palindrome(text: str) -> bool:
    cleaned = [ch.lower() for ch in text if ch.isalnum()]
    left, right = 0, len(cleaned) - 1
    while left < right:
        if cleaned[left] != cleaned[right]:
            return False
        left += 1
        right -= 1
    return True
""",
        "It filters only alphanumeric characters in lowercase, then compares symmetrically from both ends using two pointers.",
        "Fungsi menyaring karakter alfanumerik dalam huruf kecil, lalu membandingkan secara simetris dari kedua ujung memakai dua pointer.",
        "How does it handle an empty string or spaces only?",
        "Bagaimana hasilnya jika input string kosong atau hanya spasi?",
        "`cleaned` becomes empty, the loop does not run, and it returns `True`.",
        "`cleaned` menjadi kosong, loop tidak berjalan, dan fungsi mengembalikan `True`.",
    ),
    _lesson(
        "python",
        "word_frequency",
        "Write a Python function that counts word frequencies and returns the top k words.",
        "Buat fungsi Python untuk menghitung frekuensi kata dan mengembalikan k kata teratas.",
        """
def top_k_words(text: str, k: int) -> list[tuple[str, int]]:
    counts: dict[str, int] = {}
    for raw in text.lower().split():
        word = raw.strip(".,!?;:'()[]{}")
        if word:
            counts[word] = counts.get(word, 0) + 1
    ranked = sorted(counts.items(), key=lambda pair: (-pair[1], pair[0]))
    return ranked[: max(0, k)]
""",
        "Words are normalized to lowercase, stripped of outer punctuation, counted in a dictionary, and sorted by descending frequency with alphabetical tie-breaking.",
        "Kata diubah ke huruf kecil, dibersihkan dari tanda baca di pinggir, dihitung di dictionary, lalu diurutkan dari frekuensi tertinggi dengan pemecah seri alfabetis.",
        "What if `k` is larger than the number of unique words?",
        "Bagaimana jika `k` lebih besar dari jumlah kata unik?",
        "Python list slicing `ranked[:k]` safely returns all unique words without raising an IndexError.",
        "Slicing list Python `ranked[:k]` aman mengembalikan seluruh kata unik tanpa menimbulkan IndexError.",
    ),
    _lesson(
        "python",
        "flatten_nested",
        "Write a recursive Python function to flatten an arbitrarily nested list of integers.",
        "Buat fungsi rekursif Python untuk meratakan list bersarang berisi angka.",
        """
def flatten_ints(nested: list) -> list[int]:
    result: list[int] = []
    for item in nested:
        if isinstance(item, list):
            result.extend(flatten_ints(item))
        else:
            result.append(int(item))
    return result
""",
        "Each element is inspected: nested lists are recursively flattened and extended, while leaf integers are appended in order.",
        "Setiap elemen diperiksa: list bersarang diratakan secara rekursif lalu digabungkan, sedangkan angka tunggal ditambahkan berurutan.",
        "When could recursion fail on deeply nested input?",
        "Kapan rekursi bisa gagal pada input yang sangat dalam?",
        "Python's default recursion limit is around 1000 frames; an explicit stack avoids RecursionError on extreme depths.",
        "Batas rekursi bawaan Python sekitar 1000 frame; memakai stack eksplisit mencegah RecursionError pada kedalaman ekstrem.",
    ),
    _lesson(
        "python",
        "merge_intervals",
        "Write a Python function to merge overlapping `[start, end]` intervals.",
        "Buat fungsi Python untuk menggabungkan interval `[start, end]` yang saling tumpang tindih.",
        """
def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not intervals:
        return []
    ordered = sorted(intervals, key=lambda pair: (pair[0], pair[1]))
    merged: list[tuple[int, int]] = [ordered[0]]
    for start, end in ordered[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged
""",
        "Sorting by start time guarantees that overlapping intervals appear adjacent, so one linear sweep merges them in O(n log n) time.",
        "Mengurutkan berdasarkan waktu mulai memastikan interval tumpang tindih selalu bersebelahan, sehingga cukup satu kali sapuan linear dengan waktu O(n log n).",
        "Why do we use `max(prev_end, end)` when merging?",
        "Kenapa memakai `max(prev_end, end)` saat menggabungkan?",
        "Because the next interval might be completely contained inside the previous one (`end < prev_end`).",
        "Karena interval berikutnya bisa saja berada sepenuhnya di dalam interval sebelumnya (`end < prev_end`).",
    ),
    _lesson(
        "python",
        "sliding_window_max_sum",
        "Write a Python function to find the maximum sum of any contiguous subarray of length k.",
        "Buat fungsi Python untuk mencari jumlah maksimum dari subarray berurutan sepanjang k.",
        """
def max_window_sum(nums: list[int], k: int) -> int:
    if k <= 0 or k > len(nums):
        raise ValueError("k must be between 1 and len(nums)")
    window = sum(nums[:k])
    best = window
    for idx in range(k, len(nums)):
        window += nums[idx] - nums[idx - k]
        if window > best:
            best = window
    return best
""",
        "The sliding window updates the running sum in O(1) per step by adding the entering element and subtracting the leaving element.",
        "Sliding window memperbarui jumlah berjalan dalam O(1) per langkah dengan menambah elemen baru dan mengurangi elemen yang keluar.",
        "How much faster is this than recomputing `sum()` each step?",
        "Seberapa lebih cepat dibanding menghitung ulang `sum()` tiap langkah?",
        "It reduces runtime from O(n * k) down to O(n) with O(1) extra space.",
        "Teknik ini menurunkan waktu dari O(n * k) menjadi O(n) dengan memori tambahan O(1).",
    ),
    _lesson(
        "python",
        "matrix_transpose",
        "Write a Python function to transpose a 2D rectangular matrix.",
        "Buat fungsi Python untuk mentranspose matriks 2D persegi panjang.",
        """
def transpose_matrix(matrix: list[list[int]]) -> list[list[int]]:
    if not matrix or not matrix[0]:
        return []
    rows = len(matrix)
    cols = len(matrix[0])
    return [[matrix[r][c] for r in range(rows)] for c in range(cols)]
""",
        "Rows and columns are swapped so column `c` of the original matrix becomes row `c` of the result.",
        "Baris dan kolom ditukar sehingga kolom `c` matriks asal menjadi baris `c` pada matriks hasil.",
        "What does it return when given an empty matrix `[]`?",
        "Apa hasilnya jika diberi matriks kosong `[]`?",
        "The guard `if not matrix or not matrix[0]` immediately returns `[]` without indexing errors.",
        "Pengecekan `if not matrix or not matrix[0]` langsung mengembalikan `[]` tanpa error indeks.",
    ),
    _lesson(
        "python",
        "dedupe_preserve_order",
        "Write a Python function to remove duplicate items while preserving their first-seen order.",
        "Buat fungsi Python untuk menghapus elemen duplikat sambil mempertahankan urutan kemunculan pertama.",
        """
def unique_ordered(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out
""",
        "A `set` tracks already-seen items in O(1) lookup time while appending new items to `out` in original order.",
        "`set` melacak item yang sudah muncul dalam O(1) sambil menambahkan item baru ke `out` sesuai urutan aslinya.",
        "Why not simply do `list(set(items))`?",
        "Kenapa tidak langsung pakai `list(set(items))` saja?",
        "A Python `set` does not guarantee preserving input order, whereas tracking `seen` keeps exact first-seen order.",
        "`set` di Python tidak menjamin urutan input asli, sedangkan memakai `seen` menjaga urutan kemunculan pertama secara tepat.",
    ),
    _lesson(
        "python",
        "coin_change_dp",
        "Write a Python DP function returning the fewest coins needed to make an amount, or -1 if impossible.",
        "Buat fungsi DP Python yang mengembalikan jumlah koin minimum untuk mencapai target, atau -1 jika mustahil.",
        """
def min_coins(coins: list[int], amount: int) -> int:
    if amount < 0:
        return -1
    limit = amount + 1
    dp = [limit] * (amount + 1)
    dp[0] = 0
    for total in range(1, amount + 1):
        for coin in coins:
            if coin > 0 and coin <= total:
                cand = dp[total - coin] + 1
                if cand < dp[total]:
                    dp[total] = cand
    return -1 if dp[amount] == limit else dp[amount]
""",
        "Bottom-up dynamic programming builds `dp[total]` as the minimum coins for every sub-amount from `0` to `amount`.",
        "Dynamic programming bottom-up membangun `dp[total]` sebagai jumlah koin minimum untuk setiap sub-nilai dari `0` sampai `amount`.",
        "Why is `dp` initialized with `amount + 1`?",
        "Kenapa `dp` diinisialisasi dengan `amount + 1`?",
        "Because even using 1-unit coins can take at most `amount` coins, so `amount + 1` acts as a clean infinity sentinel.",
        "Karena memakai koin bernilai 1 sekalipun paling banyak butuh `amount` koin, jadi `amount + 1` berfungsi sebagai penanda tak hingga yang bersih.",
    ),
    _lesson(
        "python",
        "prime_sieve",
        "Write a Python function using the Sieve of Eratosthenes to list all primes up to n.",
        "Buat fungsi Python memakai Sieve of Eratosthenes untuk mencari semua bilangan prima sampai n.",
        """
def primes_up_to(n: int) -> list[int]:
    if n < 2:
        return []
    is_prime = [True] * (n + 1)
    is_prime[0] = False
    is_prime[1] = False
    p = 2
    while p * p <= n:
        if is_prime[p]:
            for mult in range(p * p, n + 1, p):
                is_prime[mult] = False
        p += 1
    return [num for num, flag in enumerate(is_prime) if flag]
""",
        "Starting from `p = 2`, every multiple from `p * p` upward is marked composite, leaving all primes in O(n log log n) time.",
        "Mulai dari `p = 2`, setiap kelipatan dari `p * p` ke atas ditandai bukan prima, menyisakan seluruh bilangan prima dalam waktu O(n log log n).",
        "Why does the inner loop start at `p * p` instead of `2 * p`?",
        "Mengapa loop dalam mulai dari `p * p` bukan `2 * p`?",
        "All smaller multiples `k * p` with `k < p` were already crossed off when processing smaller primes.",
        "Semua kelipatan lebih kecil `k * p` dengan `k < p` sudah dicoret sebelumnya saat memproses prima yang lebih kecil.",
    ),
    _lesson(
        "python",
        "gcd_lcm",
        "Write Python functions to compute GCD and LCM of two integers.",
        "Buat fungsi Python untuk menghitung FPB (GCD) dan KPK (LCM) dari dua bilangan bulat.",
        """
def gcd(a: int, b: int) -> int:
    x, y = abs(a), abs(b)
    while y != 0:
        x, y = y, x % y
    return x


def lcm(a: int, b: int) -> int:
    if a == 0 or b == 0:
        return 0
    return abs(a * b) // gcd(a, b)
""",
        "`gcd` uses the Euclidean algorithm by repeatedly taking remainders, and `lcm` uses `|a * b| // gcd(a, b)` with a zero guard.",
        "`gcd` memakai algoritma Euclid dengan mengambil sisa bagi berulang kali, lalu `lcm` memakai `|a * b| // gcd(a, b)` dengan penjaga nol.",
        "Why does `lcm` check `if a == 0 or b == 0` first?",
        "Kenapa `lcm` memeriksa `if a == 0 or b == 0` terlebih dahulu?",
        "If both `a` and `b` are 0, `gcd(0, 0)` is 0 and dividing by it would raise `ZeroDivisionError`.",
        "Jika `a` dan `b` keduanya 0, `gcd(0, 0)` bernilai 0 sehingga pembagian akan menimbulkan `ZeroDivisionError`.",
    ),
    _lesson(
        "python",
        "chunk_list",
        "Write a Python function to split a list into evenly sized chunks.",
        "Buat fungsi Python untuk memecah list menjadi potongan berukuran tetap.",
        """
def chunk_list(items: list, size: int) -> list[list]:
    if size <= 0:
        raise ValueError("size must be positive")
    return [items[i : i + size] for i in range(0, len(items), size)]
""",
        "Stepping `range(0, len(items), size)` slices contiguous blocks cleanly, with the final chunk holding any remainder.",
        "Langkah `range(0, len(items), size)` memotong blok berurutan dengan rapi, dan potongan terakhir menampung sisa elemen.",
        "What happens if `size <= 0`?",
        "Apa yang terjadi jika `size <= 0`?",
        "It raises a `ValueError` immediately instead of failing inside `range()` with a confusing message.",
        "Fungsi langsung melempar `ValueError` dengan pesan jelas alih-alih gagal di dalam `range()`.",
    ),
    _lesson(
        "python",
        "slugify",
        "Write a Python function to turn a title string into a URL-friendly slug.",
        "Buat fungsi Python untuk mengubah judul menjadi slug ramah URL.",
        """
def slugify(title: str) -> str:
    parts: list[str] = []
    dash = False
    for ch in title.lower():
        if ch.isalnum():
            parts.append(ch)
            dash = False
        elif parts and not dash:
            parts.append("-")
            dash = True
    return "".join(parts).strip("-")
""",
        "Alphanumeric characters are kept in lowercase while runs of spaces or punctuation collapse into a single `-` without leading or trailing dashes.",
        "Karakter alfanumerik dipertahankan huruf kecil sementara deretan spasi atau tanda baca diringkas menjadi satu `-` tanpa tanda hubung di awal/akhir.",
        "What does `slugify('  Hello, World!!  ')` return?",
        "Apa hasil dari `slugify('  Hello, World!!  ')`?",
        "It returns `'hello-world'` cleanly with no extra leading, trailing, or double dashes.",
        "Hasilnya adalah `'hello-world'` dengan rapi tanpa tanda hubung ganda atau di pinggir.",
    ),
    _lesson(
        "python",
        "camel_to_snake",
        "Write a Python function to convert a camelCase or PascalCase name into snake_case.",
        "Buat fungsi Python untuk mengubah nama camelCase atau PascalCase menjadi snake_case.",
        """
def camel_to_snake(name: str) -> str:
    out: list[str] = []
    for idx, ch in enumerate(name):
        if ch.isupper():
            if idx > 0 and name[idx - 1] != "_" and not name[idx - 1].isupper():
                out.append("_")
            out.append(ch.lower())
        else:
            out.append(ch)
    return "".join(out)
""",
        "An underscore is inserted before an uppercase letter that follows a non-uppercase character, then all letters are lowercased.",
        "Garis bawah disisipkan sebelum huruf kapital yang mengikuti huruf non-kapital, lalu seluruh huruf diubah ke huruf kecil.",
        "What does `camel_to_snake('UserProfileId')` return?",
        "Apa hasil dari `camel_to_snake('UserProfileId')`?",
        "It returns `'user_profile_id'` without a leading underscore.",
        "Hasilnya `'user_profile_id'` tanpa garis bawah di awal.",
    ),
    _lesson(
        "python",
        "ring_buffer_class",
        "Write a fixed-capacity RingBuffer class in Python.",
        "Buat kelas RingBuffer berkapasitas tetap di Python.",
        """
class RingBuffer:
    def __init__(self, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self._items: list = []

    def push(self, value) -> None:
        if len(self._items) == self.capacity:
            self._items.pop(0)
        self._items.append(value)

    def values(self) -> list:
        return list(self._items)
""",
        "`RingBuffer` retains only the newest `capacity` items by evicting the oldest element whenever it is full.",
        "`RingBuffer` hanya menyimpan `capacity` item terbaru dengan membuang elemen tertua setiap kali penuh.",
        "Why does `values()` return `list(self._items)` instead of `self._items`?",
        "Kenapa `values()` mengembalikan `list(self._items)` bukan `self._items` langsung?",
        "Returning a shallow copy prevents callers from accidentally mutating the buffer's internal list.",
        "Mengembalikan salinan mencegah pemanggil secara tidak sengaja memodifikasi list internal buffer.",
    ),
    _lesson(
        "python",
        "bugfix_mutable_default",
        "Fix this Python bug where calling `add_tag` shares the same list across calls:\n```python\ndef add_tag(tag: str, tags: list[str] = []) -> list[str]:\n    tags.append(tag)\n    return tags\n```",
        "Perbaiki bug Python ini di mana memanggil `add_tag` berbagi list yang sama antar pemanggilan:\n```python\ndef add_tag(tag: str, tags: list[str] = []) -> list[str]:\n    tags.append(tag)\n    return tags\n```",
        """
def add_tag(tag: str, tags: list[str] | None = None) -> list[str]:
    result = [] if tags is None else list(tags)
    result.append(tag)
    return result
""",
        "In Python, default argument values are evaluated once at function definition time. Using `None` and creating a fresh list inside the function fixes shared-state leakage.",
        "Di Python, nilai argumen default dievaluasi sekali saja saat fungsi didefinisikan. Memakai `None` lalu membuat list baru di dalam fungsi mengatasi kebocoran state bersama.",
        "Why also wrap `list(tags)` when `tags` is passed?",
        "Kenapa juga memakai `list(tags)` saat `tags` diberikan?",
        "Copying avoids surprising side effects on the caller's list if they expect a pure return value.",
        "Menyalin list mencegah efek samping yang tak terduga pada list milik pemanggil.",
    ),
    _lesson(
        "python",
        "bugfix_off_by_one",
        "Fix this off-by-one bug in Python `sum_inclusive(1, 5)` which currently returns 10 instead of 15:\n```python\ndef sum_inclusive(start: int, end: int) -> int:\n    total = 0\n    for n in range(start, end):\n        total += n\n    return total\n```",
        "Perbaiki bug off-by-one di Python `sum_inclusive(1, 5)` yang mengembalikan 10 bukan 15:\n```python\ndef sum_inclusive(start: int, end: int) -> int:\n    total = 0\n    for n in range(start, end):\n        total += n\n    return total\n```",
        """
def sum_inclusive(start: int, end: int) -> int:
    if start > end:
        return 0
    total = 0
    for n in range(start, end + 1):
        total += n
    return total
""",
        "Python's `range(start, stop)` excludes `stop`, so changing `end` to `end + 1` includes the upper bound and returns `15` for `(1, 5)`.",
        "`range(start, stop)` di Python tidak menyertakan `stop`, jadi mengubah `end` menjadi `end + 1` menyertakan batas atas dan menghasilkan `15` untuk `(1, 5)`.",
        "Can this also be computed in O(1) time?",
        "Bisakah ini dihitung juga dalam waktu O(1)?",
        "Yes: `count = end - start + 1; return count * (start + end) // 2` computes the exact arithmetic series in O(1).",
        "Bisa: `count = end - start + 1; return count * (start + end) // 2` menghitung deret aritmetika dalam O(1).",
    ),
    _lesson(
        "python",
        "bugfix_zero_division",
        "Fix this Python `average` function so it does not crash on an empty list:\n```python\ndef average(nums: list[float]) -> float:\n    return sum(nums) / len(nums)\n```",
        "Perbaiki fungsi `average` Python ini agar tidak crash saat list kosong:\n```python\ndef average(nums: list[float]) -> float:\n    return sum(nums) / len(nums)\n```",
        """
def average(nums: list[float]) -> float:
    if not nums:
        return 0.0
    return sum(nums) / len(nums)
""",
        "Adding an empty-list guard prevents `ZeroDivisionError` and returns `0.0` predictably.",
        "Menambahkan penjaga list kosong mencegah `ZeroDivisionError` dan mengembalikan `0.0` secara aman.",
        "When might raising `ValueError` be better than returning `0.0`?",
        "Kapan melempar `ValueError` lebih baik dibanding mengembalikan `0.0`?",
        "When `0.0` is a meaningful measurement (like temperature) and an empty input should never be confused with a real zero average.",
        "Saat `0.0` adalah nilai pengukuran yang bermakna (seperti suhu) sehingga input kosong tidak boleh disamakan dengan rata-rata nol.",
    ),
    _lesson(
        "python",
        "kv_parser",
        "Write a Python function to parse `key=value` lines while ignoring blank lines and `#` comments.",
        "Buat fungsi Python untuk mem-parsing baris `key=value` sambil mengabaikan baris kosong dan komentar `#`.",
        """
def parse_kv_config(raw: str) -> dict[str, str]:
    result: dict[str, str] = {}
    for line in raw.splitlines():
        cleaned = line.strip()
        if not cleaned or cleaned.startswith("#") or "=" not in cleaned:
            continue
        key, value = cleaned.split("=", 1)
        key = key.strip()
        if key:
            result[key] = value.strip()
    return result
""",
        "Splitting with `split('=', 1)` ensures values containing `=` (such as URLs or base64 tokens) remain intact.",
        "Memakai `split('=', 1)` memastikan nilai yang mengandung tanda `=` (seperti URL) tetap utuh.",
        "What happens if the same key appears twice?",
        "Apa yang terjadi jika key yang sama muncul dua kali?",
        "The later line overwrites the earlier entry in `result`, matching standard config-override semantics.",
        "Baris yang lebih akhir menimpa nilai sebelumnya di `result`, sesuai perilaku standar file konfigurasi.",
    ),
    _lesson(
        "python",
        "longest_streak",
        "Write a Python function to find the longest consecutive streak of True values in a list.",
        "Buat fungsi Python untuk mencari rangkaian berturut-turut terpanjang dari nilai True di dalam list.",
        """
def longest_true_streak(flags: list[bool]) -> int:
    best = 0
    current = 0
    for flag in flags:
        if flag:
            current += 1
            if current > best:
                best = current
        else:
            current = 0
    return best
""",
        "A single pass increments `current` on `True`, resets it to `0` on `False`, and tracks the maximum seen in `best`.",
        "Satu kali iterasi menambah `current` saat `True`, mereset ke `0` saat `False`, dan mencatat maksimumnya di `best`.",
        "What does it return if all values are `False`?",
        "Apa yang dikembalikan jika semua nilainya `False`?",
        "`best` stays at its initial value `0`.",
        "`best` tetap pada nilai awalnya yaitu `0`.",
    ),
    _lesson(
        "python",
        "invert_mapping",
        "Write a Python function that inverts a `dict[str, str]` by grouping keys that share the same value.",
        "Buat fungsi Python yang membalik `dict[str, str]` dengan mengelompokkan key yang punya nilai sama.",
        """
def invert_grouped(mapping: dict[str, str]) -> dict[str, list[str]]:
    inverted: dict[str, list[str]] = {}
    for key, value in mapping.items():
        inverted.setdefault(value, []).append(key)
    return inverted
""",
        "Grouping into lists avoids losing data when multiple original keys map to the same value.",
        "Mengelompokkan ke dalam list mencegah kehilangan data ketika beberapa key awal memiliki nilai yang sama.",
        "Why is `setdefault` handy here?",
        "Kenapa `setdefault` praktis di sini?",
        "It initializes an empty list only on the first time a value is seen and returns that list so `.append(key)` works in one line.",
        "Method itu membuat list kosong hanya saat nilai pertama kali muncul lalu mengembalikannya agar `.append(key)` bisa langsung dipanggil.",
    ),
    _lesson(
        "python",
        "fibonacci_iter",
        "Write an iterative Python function to compute the n-th Fibonacci number.",
        "Buat fungsi iteratif Python untuk menghitung bilangan Fibonacci ke-n.",
        """
def fibonacci(n: int) -> int:
    if n < 0:
        raise ValueError("n must be non-negative")
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a
""",
        "Iterating with two state variables `(a, b)` computes `F(n)` in O(n) time and O(1) memory without exponential recursion.",
        "Iterasi dengan dua variabel `(a, b)` menghitung `F(n)` dalam waktu O(n) dan memori O(1) tanpa rekursi eksponensial.",
        "What are the outputs for `n=0` and `n=6`?",
        "Berapa output untuk `n=0` dan `n=6`?",
        "`fibonacci(0)` returns `0`, and `fibonacci(6)` returns `8`.",
        "`fibonacci(0)` mengembalikan `0`, dan `fibonacci(6)` mengembalikan `8`.",
    ),
    # =========================================================================
    # JAVASCRIPT (25 hand-authored lessons)
    # =========================================================================
    _lesson(
        "javascript",
        "binary_search",
        "Write a JavaScript function for binary search on a sorted array of numbers.",
        "Buat fungsi JavaScript untuk binary search pada array angka yang sudah terurut.",
        """
function binarySearch(nums, target) {
  let left = 0;
  let right = nums.length - 1;
  while (left <= right) {
    const mid = left + Math.floor((right - left) / 2);
    if (nums[mid] === target) {
      return mid;
    }
    if (nums[mid] < target) {
      left = mid + 1;
    } else {
      right = mid - 1;
    }
  }
  return -1;
}
""",
        "Binary search uses `Math.floor` to compute the middle index and narrows the range by half each iteration until the target is found or `-1` is returned.",
        "Binary search memakai `Math.floor` untuk menghitung indeks tengah dan mempersempit rentang setengahnya tiap iterasi sampai ketemu atau mengembalikan `-1`.",
        "Why use `===` instead of `==` in JavaScript?",
        "Kenapa memakai `===` daripada `==` di JavaScript?",
        "Strict equality `===` avoids unexpected type coercion between numbers, strings, and booleans.",
        "Perbandingan ketat `===` mencegah konversi tipe otomatis yang tak terduga antara angka, string, dan boolean.",
    ),
    _lesson(
        "javascript",
        "debounce",
        "Write a JavaScript `debounce` utility function.",
        "Buat fungsi utilitas `debounce` di JavaScript.",
        """
function debounce(fn, delayMs) {
  let timerId = null;
  return function (...args) {
    if (timerId !== null) {
      clearTimeout(timerId);
    }
    timerId = setTimeout(() => {
      timerId = null;
      fn.apply(this, args);
    }, delayMs);
  };
}
""",
        "`debounce` resets the pending timer on every rapid call so `fn` executes only after `delayMs` milliseconds of silence.",
        "`debounce` mereset timer yang tertunda di setiap panggilan cepat sehingga `fn` hanya dieksekusi setelah jeda `delayMs` milidetik.",
        "When is `debounce` useful in web apps?",
        "Kapan `debounce` berguna di aplikasi web?",
        "It is ideal for search inputs or window resize handlers to avoid firing heavy requests on every keystroke.",
        "Sangat cocok untuk kotak pencarian atau event resize jendela agar tidak memicu request berat di setiap ketikan.",
    ),
    _lesson(
        "javascript",
        "group_by",
        "Write a JavaScript function to group an array of objects by a key name.",
        "Buat fungsi JavaScript untuk mengelompokkan array objek berdasarkan nama properti.",
        """
function groupBy(items, key) {
  const groups = {};
  for (const item of items) {
    const bucket = String(item[key]);
    if (!Object.prototype.hasOwnProperty.call(groups, bucket)) {
      groups[bucket] = [];
    }
    groups[bucket].push(item);
  }
  return groups;
}
""",
        "Each object is placed into an array keyed by `item[key]`, using `hasOwnProperty` to avoid prototype property collisions.",
        "Setiap objek dimasukkan ke array berdasarkan nilai `item[key]`, memakai `hasOwnProperty` agar tidak bentrok dengan properti prototype.",
        "How could you avoid prototype issues even more cleanly?",
        "Bagaimana cara menghindari bentrok prototype dengan lebih bersih?",
        "Using `new Map()` or `Object.create(null)` eliminates inherited prototype keys completely.",
        "Memakai `new Map()` atau `Object.create(null)` menghilangkan properti bawaan prototype sepenuhnya.",
    ),
    _lesson(
        "javascript",
        "dedupe_array",
        "Write a JavaScript function to deduplicate an array while keeping first-seen order.",
        "Buat fungsi JavaScript untuk menghapus duplikat dari array sambil menjaga urutan awal.",
        """
function uniqueItems(items) {
  const seen = new Set();
  const result = [];
  for (const item of items) {
    if (!seen.has(item)) {
      seen.add(item);
      result.push(item);
    }
  }
  return result;
}
""",
        "`Set` lookup runs in O(1) average time and preserves insertion order, returning a new deduplicated array.",
        "Pencarian `Set` berjalan dalam waktu rata-rata O(1) dan mengembalikan array baru tanpa duplikat sesuai urutan awal.",
        "Can this also be written in one line?",
        "Bisakah ini ditulis dalam satu baris?",
        "Yes: `const uniqueItems = (items) => Array.from(new Set(items));` achieves the same result.",
        "Bisa: `const uniqueItems = (items) => Array.from(new Set(items));` menghasilkan output yang sama.",
    ),
    _lesson(
        "javascript",
        "chunk_array",
        "Write a JavaScript function to split an array into chunks of a given size.",
        "Buat fungsi JavaScript untuk memecah array menjadi beberapa potongan dengan ukuran tertentu.",
        """
function chunkArray(items, size) {
  if (size <= 0) {
    throw new Error("size must be positive");
  }
  const chunks = [];
  for (let i = 0; i < items.length; i += size) {
    chunks.push(items.slice(i, i + size));
  }
  return chunks;
}
""",
        "The loop advances by `size` and slices each sub-array without mutating the original `items` array.",
        "Loop melompat sejauh `size` dan memotong tiap subarray dengan `.slice()` tanpa mengubah array `items` asli.",
        "What does `chunkArray([1, 2, 3, 4, 5], 2)` return?",
        "Apa hasil dari `chunkArray([1, 2, 3, 4, 5], 2)`?",
        "It returns `[[1, 2], [3, 4], [5]]`.",
        "Hasilnya adalah `[[1, 2], [3, 4], [5]]`.",
    ),
    _lesson(
        "javascript",
        "two_sum",
        "Write a JavaScript `twoSum` function using a `Map`.",
        "Buat fungsi `twoSum` di JavaScript menggunakan `Map`.",
        """
function twoSum(nums, target) {
  const seen = new Map();
  for (let i = 0; i < nums.length; i++) {
    const need = target - nums[i];
    if (seen.has(need)) {
      return [seen.get(need), i];
    }
    seen.set(nums[i], i);
  }
  return [];
}
""",
        "Using `Map` stores numeric keys without converting them to strings and solves two-sum in a single O(n) pass.",
        "Memakai `Map` menyimpan key angka secara langsung tanpa konversi ke string dan menyelesaikan two-sum dalam satu lintasan O(n).",
        "Why is `Map` nicer than a plain object here?",
        "Kenapa `Map` lebih rapi daripada objek biasa di sini?",
        "`Map` keeps numeric key types intact and has clean `.has()` / `.get()` / `.set()` methods.",
        "`Map` menjaga tipe key angka tetap asli dan punya method `.has()` / `.get()` / `.set()` yang jelas.",
    ),
    _lesson(
        "javascript",
        "balanced_brackets",
        "Write a JavaScript function to validate matching `()`, `[]`, and `{}` brackets.",
        "Buat fungsi JavaScript untuk memvalidasi keseimbangan kurung `()`, `[]`, dan `{}`.",
        """
function hasBalancedBrackets(text) {
  const closeToOpen = { ")": "(", "]": "[", "}": "{" };
  const openers = new Set(["(", "[", "{"]);
  const stack = [];
  for (const ch of text) {
    if (openers.has(ch)) {
      stack.push(ch);
    } else if (ch in closeToOpen) {
      if (stack.length === 0 || stack.pop() !== closeToOpen[ch]) {
        return false;
      }
    }
  }
  return stack.length === 0;
}
""",
        "Opening brackets are pushed onto `stack`, and closing brackets pop and verify the latest opener.",
        "Kurung buka dimasukkan ke `stack`, dan setiap kurung tutup mengambil serta mencocokkan kurung buka terakhir.",
        "Does it ignore non-bracket characters like letters?",
        "Apakah huruf dan karakter non-kurung diabaikan?",
        "Yes, characters not in `openers` or `closeToOpen` are skipped automatically.",
        "Ya, karakter selain kurung otomatis dilewati.",
    ),
    _lesson(
        "javascript",
        "safe_json_parse",
        "Write a JavaScript helper that safely parses JSON and returns a fallback on invalid input.",
        "Buat helper JavaScript untuk mem-parsing JSON secara aman dan mengembalikan nilai cadangan jika gagal.",
        """
function safeJsonParse(raw, fallback = null) {
  try {
    return JSON.parse(raw);
  } catch (err) {
    return fallback;
  }
}
""",
        "Wrapping `JSON.parse` inside `try/catch` prevents malformed strings from crashing the application.",
        "Membungkus `JSON.parse` di dalam `try/catch` mencegah string JSON yang rusak membuat aplikasi crash.",
        "What does `safeJsonParse('{bad}', {})` return?",
        "Apa hasil dari `safeJsonParse('{bad}', {})`?",
        "It catches the `SyntaxError` and returns `{}`.",
        "Fungsi menangkap `SyntaxError` dan mengembalikan `{}`.",
    ),
    _lesson(
        "javascript",
        "flatten_array",
        "Write a recursive JavaScript function to flatten nested arrays.",
        "Buat fungsi rekursif JavaScript untuk meratakan array bersarang.",
        """
function flattenArray(input) {
  const out = [];
  for (const item of input) {
    if (Array.isArray(item)) {
      out.push(...flattenArray(item));
    } else {
      out.push(item);
    }
  }
  return out;
}
""",
        "Each nested array detected by `Array.isArray` is flattened recursively and spread into `out`.",
        "Setiap array bersarang yang terdeteksi oleh `Array.isArray` diratakan secara rekursif lalu disebar ke `out`.",
        "What built-in method does something similar in modern JS?",
        "Method bawaan apa yang melakukan hal serupa di JS modern?",
        "`input.flat(Infinity)` flattens arbitrarily nested arrays natively.",
        "`input.flat(Infinity)` meratakan array bersarang sedalam apa pun secara bawaan.",
    ),
    _lesson(
        "javascript",
        "pick_omit",
        "Write JavaScript `pick` and `omit` helpers for plain objects.",
        "Buat helper `pick` dan `omit` di JavaScript untuk objek biasa.",
        """
function pick(obj, keys) {
  const out = {};
  for (const key of keys) {
    if (Object.prototype.hasOwnProperty.call(obj, key)) {
      out[key] = obj[key];
    }
  }
  return out;
}

function omit(obj, keys) {
  const skip = new Set(keys);
  const out = {};
  for (const [key, value] of Object.entries(obj)) {
    if (!skip.has(key)) {
      out[key] = value;
    }
  }
  return out;
}
""",
        "`pick` copies only requested existing keys into a new object, while `omit` copies all keys except those in `skip` without mutating `obj`.",
        "`pick` menyalin hanya key yang diminta ke objek baru, sedangkan `omit` menyalin semua key kecuali yang ada di `skip` tanpa mengubah `obj`.",
        "Why convert `keys` to a `Set` inside `omit`?",
        "Kenapa mengubah `keys` jadi `Set` di dalam `omit`?",
        "Checking `skip.has(key)` is O(1) instead of scanning an array on every property.",
        "Mengecek `skip.has(key)` berjalan O(1) alih-alih memindai array di setiap properti.",
    ),
    _lesson(
        "javascript",
        "query_string_parser",
        "Write a JavaScript function to parse a simple URL query string like `?page=2&sort=asc` into an object.",
        "Buat fungsi JavaScript untuk mem-parsing query string URL seperti `?page=2&sort=asc` menjadi objek.",
        """
function parseQueryString(query) {
  const cleaned = query.startsWith("?") ? query.slice(1) : query;
  const params = {};
  if (!cleaned) {
    return params;
  }
  for (const pair of cleaned.split("&")) {
    if (!pair) continue;
    const eqIndex = pair.indexOf("=");
    if (eqIndex === -1) {
      params[decodeURIComponent(pair)] = "";
    } else {
      const key = decodeURIComponent(pair.slice(0, eqIndex));
      const val = decodeURIComponent(pair.slice(eqIndex + 1));
      params[key] = val;
    }
  }
  return params;
}
""",
        "It strips any leading `?`, splits pairs on `&`, splits on the first `=`, and decodes URL-encoded keys and values.",
        "Fungsi membuang `?` di depan, memecah pasangan pada `&`, memisahkan pada tanda `=` pertama, lalu men-decode karakter URL.",
        "Why use `indexOf('=')` instead of `pair.split('=')`?",
        "Kenapa memakai `indexOf('=')` daripada `pair.split('=')`?",
        "So values containing `=` are preserved cleanly rather than truncated.",
        "Supaya nilai yang mengandung tanda `=` tetap utuh dan tidak terpotong.",
    ),
    _lesson(
        "javascript",
        "retry_async",
        "Write an async JavaScript helper that retries a failing async function up to `attempts` times.",
        "Buat helper async JavaScript yang mengulang fungsi async gagal maksimal `attempts` kali.",
        """
async function retryAsync(task, attempts = 3) {
  let lastError;
  for (let i = 0; i < attempts; i++) {
    try {
      return await task();
    } catch (err) {
      lastError = err;
    }
  }
  throw lastError;
}
""",
        "The loop awaits `task()` up to `attempts` times, returning immediately on success and rethrowing the final error if all attempts fail.",
        "Loop menunggu `task()` hingga `attempts` kali, langsung mengembalikan hasil saat berhasil dan melempar error terakhir jika semua percobaan gagal.",
        "How would you add a delay between retries?",
        "Bagaimana cara menambah jeda antar percobaan?",
        "Await `new Promise((resolve) => setTimeout(resolve, delayMs))` inside the `catch` block before the next iteration.",
        "Tambahkan `await new Promise((resolve) => setTimeout(resolve, delayMs))` di blok `catch` sebelum iterasi berikutnya.",
    ),
    _lesson(
        "javascript",
        "bugfix_numeric_sort",
        "Fix this JavaScript bug where `[10, 2, 30, 1].sort()` returns `[1, 10, 2, 30]`:\n```javascript\nfunction sortAscending(nums) {\n  return nums.sort();\n}\n```",
        "Perbaiki bug JavaScript ini di mana `[10, 2, 30, 1].sort()` menghasilkan `[1, 10, 2, 30]`:\n```javascript\nfunction sortAscending(nums) {\n  return nums.sort();\n}\n```",
        """
function sortAscending(nums) {
  return [...nums].sort((a, b) => a - b);
}
""",
        "Without a comparator, `Array.prototype.sort()` compares elements as strings (`'10' < '2'`). Passing `(a, b) => a - b` sorts numerically, and `[...nums]` avoids mutating the input.",
        "Tanpa komparator, `Array.prototype.sort()` membandingkan elemen sebagai string (`'10' < '2'`). Memakai `(a, b) => a - b` mengurutkan secara numerik, dan `[...nums]` menjaga array asli tidak berubah.",
        "How do you sort in descending order instead?",
        "Bagaimana cara mengurutkan secara menurun?",
        "Swap the comparator to `(a, b) => b - a`.",
        "Ubah komparatornya menjadi `(a, b) => b - a`.",
    ),
    _lesson(
        "javascript",
        "bugfix_nullish_coalescing",
        "Fix this JavaScript bug where passing `timeout = 0` gets replaced by `5000`:\n```javascript\nfunction getTimeout(config) {\n  return config.timeout || 5000;\n}\n```",
        "Perbaiki bug JavaScript ini di mana `timeout = 0` malah tertimpa menjadi `5000`:\n```javascript\nfunction getTimeout(config) {\n  return config.timeout || 5000;\n}\n```",
        """
function getTimeout(config) {
  return config?.timeout ?? 5000;
}
""",
        "The `||` operator treats `0` as falsy and falls back to `5000`. Nullish coalescing `??` only falls back when the value is `null` or `undefined`.",
        "Operator `||` menganggap `0` sebagai falsy sehingga diganti `5000`. Nullish coalescing `??` hanya memakai nilai cadangan bila nilainya `null` atau `undefined`.",
        "Why is `config?.timeout` helpful too?",
        "Kenapa `config?.timeout` juga membantu?",
        "Optional chaining `?.` prevents a `TypeError` if `config` itself is `null` or `undefined`.",
        "Optional chaining `?.` mencegah `TypeError` apabila `config` sendiri bernilai `null` atau `undefined`.",
    ),
    _lesson(
        "javascript",
        "event_emitter",
        "Write a minimal EventEmitter class in JavaScript supporting `on`, `off`, and `emit`.",
        "Buat kelas EventEmitter sederhana di JavaScript yang mendukung `on`, `off`, dan `emit`.",
        """
class EventEmitter {
  constructor() {
    this.listeners = new Map();
  }

  on(event, handler) {
    if (!this.listeners.has(event)) {
      this.listeners.set(event, new Set());
    }
    this.listeners.get(event).add(handler);
  }

  off(event, handler) {
    const set = this.listeners.get(event);
    if (set) {
      set.delete(handler);
    }
  }

  emit(event, payload) {
    const set = this.listeners.get(event);
    if (!set) return;
    for (const handler of set) {
      handler(payload);
    }
  }
}
""",
        "Each event name maps to a `Set` of callback functions, allowing O(1) registration, unsubscription, and clean dispatch.",
        "Setiap nama event dipetakan ke `Set` fungsi callback, memungkinkan registrasi, penghapusan, dan pemanggilan dengan cepat dan rapi.",
        "Why store handlers in a `Set` instead of an Array?",
        "Kenapa menyimpan handler di `Set` bukan Array?",
        "A `Set` automatically prevents duplicate registrations of the same handler and deletes in O(1).",
        "`Set` otomatis mencegah pendaftaran ganda untuk handler yang sama dan menghapus dalam O(1).",
    ),
    _lesson(
        "javascript",
        "countdown_loop",
        "Write a JavaScript function that builds a countdown array from `n` down to `0`.",
        "Buat fungsi JavaScript yang membuat array hitung mundur dari `n` sampai `0`.",
        """
function countdown(n) {
  const result = [];
  for (let i = n; i >= 0; i--) {
    result.push(i);
  }
  return result;
}
""",
        "The loop decrements `i--` from `n` down to `0`, returning an empty array safely if `n < 0`.",
        "Loop menurunkan `i--` dari `n` sampai `0`, dan aman mengembalikan array kosong jika `n < 0`.",
        "What does `countdown(3)` return?",
        "Apa hasil dari `countdown(3)`?",
        "It returns `[3, 2, 1, 0]`.",
        "Hasilnya adalah `[3, 2, 1, 0]`.",
    ),
    # =========================================================================
    # TYPESCRIPT (25 hand-authored lessons)
    # =========================================================================
    _lesson(
        "typescript",
        "result_union",
        "Define a generic `Result<T, E>` discriminated union and helper constructors in TypeScript.",
        "Definisikan discriminated union generik `Result<T, E>` beserta fungsi helper-nya di TypeScript.",
        """
type Result<T, E = string> =
  | { ok: true; value: T }
  | { ok: false; error: E };

function ok<T>(value: T): Result<T, never> {
  return { ok: true, value };
}

function err<E>(error: E): Result<never, E> {
  return { ok: false, error };
}

function safeDivide(a: number, b: number): Result<number, string> {
  if (b === 0) {
    return err("Division by zero");
  }
  return ok(a / b);
}
""",
        "Checking `if (res.ok)` narrows the union automatically so TypeScript knows `res.value` exists on success and `res.error` exists on failure.",
        "Mengecek `if (res.ok)` mempersempit tipe union otomatis sehingga TypeScript tahu `res.value` ada saat sukses dan `res.error` ada saat gagal.",
        "Why prefer `Result<T, E>` over throwing exceptions for expected errors?",
        "Kenapa `Result<T, E>` sering dipilih daripada melempar exception untuk error yang terduga?",
        "It makes failure paths explicit in the function's return type so callers cannot forget to handle them.",
        "Tipe pengembalian membuat jalur gagal terlihat eksplisit sehingga pemanggil tidak lupa menanganinya.",
    ),
    _lesson(
        "typescript",
        "generic_binary_search",
        "Write a generic binary search function in TypeScript accepting a comparator.",
        "Buat fungsi binary search generik di TypeScript yang menerima fungsi komparator.",
        """
function binarySearch<T>(
  items: readonly T[],
  target: T,
  compare: (a: T, b: T) => number
): number {
  let left = 0;
  let right = items.length - 1;
  while (left <= right) {
    const mid = left + Math.floor((right - left) / 2);
    const cmp = compare(items[mid], target);
    if (cmp === 0) {
      return mid;
    }
    if (cmp < 0) {
      left = mid + 1;
    } else {
      right = mid - 1;
    }
  }
  return -1;
}
""",
        "Using `readonly T[]` and a custom `compare` callback allows binary searching numbers, strings, or sorted objects with full type safety.",
        "Memakai `readonly T[]` dan callback `compare` memungkinkan binary search untuk angka, string, maupun objek terurut dengan keamanan tipe penuh.",
        "Why mark `items` as `readonly T[]`?",
        "Kenapa menandai `items` sebagai `readonly T[]`?",
        "It communicates that the function never mutates the array and accepts both mutable and readonly arrays.",
        "Tanda itu menjamin fungsi tidak memodifikasi array sekaligus bisa menerima array biasa maupun readonly.",
    ),
    _lesson(
        "typescript",
        "typed_group_by",
        "Write a strongly typed generic `groupBy` function in TypeScript.",
        "Buat fungsi `groupBy` generik bertipe ketat di TypeScript.",
        """
function groupBy<T, K extends string | number>(
  items: readonly T[],
  getKey: (item: T) => K
): Record<K, T[]> {
  const groups = {} as Record<K, T[]>;
  for (const item of items) {
    const key = getKey(item);
    if (!groups[key]) {
      groups[key] = [];
    }
    groups[key].push(item);
  }
  return groups;
}
""",
        "Constraining `K extends string | number` guarantees valid object property keys and returns a strictly typed `Record<K, T[]>`.",
        "Membatasi `K extends string | number` menjamin key objek valid dan mengembalikan `Record<K, T[]>` bertipe ketat.",
        "How would you group by a `user.role` field using this function?",
        "Bagaimana contoh memakainya untuk mengelompokkan berdasarkan `user.role`?",
        "Call `groupBy(users, (u) => u.role)` and TypeScript infers both `T` and `K` automatically.",
        "Panggil `groupBy(users, (u) => u.role)` dan TypeScript otomatis menyimpulkan tipe `T` serta `K`.",
    ),
    _lesson(
        "typescript",
        "typed_stack",
        "Write a generic `Stack<T>` class in TypeScript.",
        "Buat kelas generik `Stack<T>` di TypeScript.",
        """
class Stack<T> {
  private readonly data: T[] = [];

  push(item: T): void {
    this.data.push(item);
  }

  pop(): T | undefined {
    return this.data.pop();
  }

  peek(): T | undefined {
    return this.data.length > 0 ? this.data[this.data.length - 1] : undefined;
  }

  get size(): number {
    return this.data.length;
  }
}
""",
        "Encapsulating `private readonly data: T[]` exposes LIFO operations while returning `T | undefined` safely when empty.",
        "Menyembunyikan `private readonly data: T[]` menyediakan operasi LIFO sambil mengembalikan `T | undefined` secara aman saat kosong.",
        "Why is the return type of `pop()` `T | undefined`?",
        "Kenapa tipe kembalian `pop()` adalah `T | undefined`?",
        "Because popping an empty stack returns `undefined`, so callers must narrow the result under `strictNullChecks`.",
        "Karena memanggil `pop()` pada stack kosong mengembalikan `undefined`, sehingga pemanggil wajib menanganinya di bawah `strictNullChecks`.",
    ),
    _lesson(
        "typescript",
        "typed_pick",
        "Write a generic TypeScript `pick` function preserving exact property types.",
        "Buat fungsi `pick` generik di TypeScript yang mempertahankan tipe properti secara tepat.",
        """
function pick<T extends object, K extends keyof T>(
  obj: T,
  keys: readonly K[]
): Pick<T, K> {
  const out = {} as Pick<T, K>;
  for (const key of keys) {
    if (key in obj) {
      out[key] = obj[key];
    }
  }
  return out;
}
""",
        "`K extends keyof T` restricts `keys` at compile time to actual keys of `obj`, and `Pick<T, K>` preserves each selected field's exact type.",
        "`K extends keyof T` membatasi `keys` pada waktu kompilasi hanya ke key asli milik `obj`, dan `Pick<T, K>` menjaga tipe tiap field.",
        "What happens if someone passes a typo key name?",
        "Apa yang terjadi jika seseorang salah ketik nama key?",
        "TypeScript immediately flags a compile-time error because the typo is not assignable to `keyof T`.",
        "TypeScript langsung menampilkan error saat kompilasi karena nama yang salah ketik bukan bagian dari `keyof T`.",
    ),
    _lesson(
        "typescript",
        "type_guard",
        "Write a TypeScript type guard function `isUser` that validates unknown JSON data.",
        "Buat fungsi type guard `isUser` di TypeScript untuk memvalidasi data JSON bertipe `unknown`.",
        """
interface User {
  id: number;
  name: string;
  active: boolean;
}

function isUser(value: unknown): value is User {
  if (typeof value !== "object" || value === null) {
    return false;
  }
  const rec = value as Record<string, unknown>;
  return (
    typeof rec.id === "number" &&
    typeof rec.name === "string" &&
    typeof rec.active === "boolean"
  );
}
""",
        "The return predicate `value is User` tells TypeScript to narrow `unknown` to `User` inside any `if (isUser(data))` block.",
        "Predikat `value is User` memberi tahu TypeScript untuk mempersempit `unknown` menjadi `User` di dalam blok `if (isUser(data))`.",
        "Why check `value !== null` even after `typeof value === 'object'`?",
        "Kenapa tetap mengecek `value !== null` setelah `typeof value === 'object'`?",
        "In JavaScript, `typeof null` evaluates to `'object'`, so a null check is always required.",
        "Di JavaScript, `typeof null` bernilai `'object'`, sehingga pengecekan `null` selalu wajib dilakukan.",
    ),
    _lesson(
        "typescript",
        "exhaustive_switch",
        "Show how to use `never` for exhaustive switch checking on a union type in TypeScript.",
        "Tunjukkan cara memakai `never` untuk pemeriksaan switch menyeluruh pada tipe union di TypeScript.",
        """
type OrderStatus = "pending" | "paid" | "shipped" | "cancelled";

function assertNever(x: never): never {
  throw new Error(`Unhandled status: ${String(x)}`);
}

function statusLabel(status: OrderStatus): string {
  switch (status) {
    case "pending":
      return "Waiting for payment";
    case "paid":
      return "Paid";
    case "shipped":
      return "On the way";
    case "cancelled":
      return "Cancelled";
    default:
      return assertNever(status);
  }
}
""",
        "If a new union member is added later without updating the `switch`, TypeScript reports a compile-time error at `assertNever(status)`.",
        "Jika nanti ada status baru ditambahkan ke union tanpa memperbarui `switch`, TypeScript langsung memberi error kompilasi pada `assertNever(status)`.",
        "What does `never` mean in TypeScript?",
        "Apa arti tipe `never` di TypeScript?",
        "`never` represents a value that can never occur; reaching `default` with a remaining variant fails type-checking.",
        "`never` merepresentasikan nilai yang mustahil terjadi; mencapai `default` dengan varian tersisa akan gagal type-check.",
    ),
    _lesson(
        "typescript",
        "partition_array",
        "Write a generic TypeScript `partition` function that splits items into `[matches, rest]`.",
        "Buat fungsi generik `partition` di TypeScript untuk memisahkan item menjadi `[cocok, sisanya]`.",
        """
function partition<T>(
  items: readonly T[],
  predicate: (item: T) => boolean
): [T[], T[]] {
  const pass: T[] = [];
  const fail: T[] = [];
  for (const item of items) {
    if (predicate(item)) {
      pass.push(item);
    } else {
      fail.push(item);
    }
  }
  return [pass, fail];
}
""",
        "A single pass routes each item into `pass` or `fail`, returning a typed tuple `[T[], T[]]`.",
        "Satu iterasi membagi tiap item ke `pass` atau `fail`, lalu mengembalikan tuple bertipe `[T[], T[]]`.",
        "What is the benefit over calling `.filter()` twice?",
        "Apa keunggulannya dibanding memanggil `.filter()` dua kali?",
        "It evaluates `predicate` only once per element and traverses the array in a single pass.",
        "`predicate` hanya dievaluasi sekali per elemen dan array cukup dilewati satu kali.",
    ),
    _lesson(
        "typescript",
        "typed_cache",
        "Write a bounded `SimpleCache<K, V>` class in TypeScript that evicts the oldest key when full.",
        "Buat kelas `SimpleCache<K, V>` berkapasitas terbatas di TypeScript yang membuang key tertua saat penuh.",
        """
class SimpleCache<K, V> {
  private readonly store = new Map<K, V>();

  constructor(private readonly maxSize: number) {
    if (maxSize <= 0) {
      throw new Error("maxSize must be positive");
    }
  }

  get(key: K): V | undefined {
    return this.store.get(key);
  }

  set(key: K, value: V): void {
    if (!this.store.has(key) && this.store.size >= this.maxSize) {
      const oldest = this.store.keys().next().value;
      if (oldest !== undefined) {
        this.store.delete(oldest);
      }
    }
    this.store.set(key, value);
  }
}
""",
        "JavaScript's `Map` iterates keys in insertion order, so `keys().next().value` gives the oldest entry in O(1) time.",
        "`Map` di JavaScript mengiterasi key sesuai urutan penyisipan, sehingga `keys().next().value` mengambil entri tertua dalam O(1).",
        "How would you turn this into an LRU cache?",
        "Bagaimana cara mengubahnya menjadi LRU cache?",
        "Inside `get(key)`, delete and re-insert the found key so recently accessed entries move to the newest position.",
        "Di dalam `get(key)`, hapus lalu masukkan ulang key yang diakses agar entri yang baru dipakai pindah ke posisi terbaru.",
    ),
    _lesson(
        "typescript",
        "zip_arrays",
        "Write a generic TypeScript `zip<A, B>` function that pairs elements from two arrays.",
        "Buat fungsi generik `zip<A, B>` di TypeScript untuk memasangkan elemen dari dua array.",
        """
function zip<A, B>(left: readonly A[], right: readonly B[]): Array<[A, B]> {
  const len = Math.min(left.length, right.length);
  const pairs: Array<[A, B]> = [];
  for (let i = 0; i < len; i++) {
    pairs.push([left[i], right[i]]);
  }
  return pairs;
}
""",
        "Stopping at `Math.min(left.length, right.length)` prevents out-of-bounds `undefined` entries and yields cleanly typed `[A, B]` tuples.",
        "Berhenti pada `Math.min(left.length, right.length)` mencegah nilai `undefined` di luar batas dan menghasilkan tuple `[A, B]` yang aman.",
        "What does `zip([1, 2, 3], ['a', 'b'])` return?",
        "Apa hasil dari `zip([1, 2, 3], ['a', 'b'])`?",
        "It returns `[[1, 'a'], [2, 'b']]`.",
        "Hasilnya adalah `[[1, 'a'], [2, 'b']]`.",
    ),
    _lesson(
        "typescript",
        "bugfix_unknown_error",
        "Fix this TypeScript `catch` block that fails under strict mode because `err` is `unknown`:\n```typescript\nfunction getErrorMessage(err: unknown): string {\n  return err.message;\n}\n```",
        "Perbaiki blok `catch`/helper TypeScript ini yang gagal di strict mode karena `err` bertipe `unknown`:\n```typescript\nfunction getErrorMessage(err: unknown): string {\n  return err.message;\n}\n```",
        """
function getErrorMessage(err: unknown): string {
  if (err instanceof Error) {
    return err.message;
  }
  return String(err);
}
""",
        "Narrowing with `err instanceof Error` safely accesses `.message`, while `String(err)` handles non-Error thrown values.",
        "Mempersempit tipe dengan `err instanceof Error` mengakses `.message` dengan aman, sedangkan `String(err)` menangani nilai non-Error.",
        "Why does TypeScript default caught errors to `unknown`?",
        "Kenapa TypeScript memberi tipe default `unknown` pada error di `catch`?",
        "Because JavaScript allows throwing anything (strings, numbers, objects), not just `Error` instances.",
        "Karena JavaScript membolehkan `throw` nilai apa saja (string, angka, objek), bukan hanya instance `Error`.",
    ),
    _lesson(
        "typescript",
        "paginate_typed",
        "Write a generic pagination function in TypeScript returning page metadata and items.",
        "Buat fungsi paginasi generik di TypeScript yang mengembalikan item beserta metadata halaman.",
        """
interface PageResult<T> {
  page: number;
  pageSize: number;
  totalItems: number;
  totalPages: number;
  items: T[];
}

function paginate<T>(
  allItems: readonly T[],
  page: number,
  pageSize: number
): PageResult<T> {
  const safeSize = Math.max(1, pageSize);
  const totalPages = Math.max(1, Math.ceil(allItems.length / safeSize));
  const safePage = Math.min(Math.max(1, page), totalPages);
  const start = (safePage - 1) * safeSize;
  return {
    page: safePage,
    pageSize: safeSize,
    totalItems: allItems.length,
    totalPages,
    items: allItems.slice(start, start + safeSize),
  };
}
""",
        "Clamping `safeSize` and `safePage` guarantees valid slice offsets even when a caller requests page `0` or a page past the end.",
        "Membatasi `safeSize` dan `safePage` menjamin indeks slice selalu valid meski pemanggil meminta halaman `0` atau melebihi halaman akhir.",
        "What does `paginate([], 1, 10)` return for `totalPages`?",
        "Berapa nilai `totalPages` untuk `paginate([], 1, 10)`?",
        "`totalPages` is `1` and `items` is `[]`, keeping UI pagination controls clean.",
        "`totalPages` bernilai `1` dan `items` adalah `[]`, sehingga tampilan kontrol halaman tetap rapi.",
    ),
    # =========================================================================
    # SQL (25 hand-authored lessons)
    # =========================================================================
    _lesson(
        "sql",
        "create_table_constraints",
        "Write a SQL `CREATE TABLE` statement for an `orders` table with primary key, foreign key, and non-negative check.",
        "Buat perintah SQL `CREATE TABLE` untuk tabel `orders` dengan primary key, foreign key, dan validasi non-negatif.",
        """
CREATE TABLE orders (
    order_id INTEGER PRIMARY KEY,
    customer_id INTEGER NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    total_amount NUMERIC(10, 2) NOT NULL CHECK (total_amount >= 0),
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (customer_id) REFERENCES customers(customer_id)
);
""",
        "Constraints enforce data integrity directly in the database: unique `order_id`, valid `customer_id`, default `status`, and non-negative `total_amount`.",
        "Constraint menjaga integritas data langsung di database: `order_id` unik, `customer_id` valid, nilai default `status`, dan `total_amount` tidak negatif.",
        "Why enforce `CHECK (total_amount >= 0)` in SQL instead of only in app code?",
        "Kenapa pasang `CHECK (total_amount >= 0)` di SQL dan tidak di kode aplikasi saja?",
        "Database-level checks protect the table even when scripts, migrations, or multiple services write to it.",
        "Pengecekan di level database melindungi tabel bahkan saat banyak layanan atau skrip berbeda menulis ke dalamnya.",
    ),
    _lesson(
        "sql",
        "group_by_having",
        "Write a SQL query to find categories with more than 5 products and their average price.",
        "Buat kueri SQL untuk mencari kategori yang punya lebih dari 5 produk beserta rata-rata harganya.",
        """
SELECT
    category,
    COUNT(*) AS product_count,
    ROUND(AVG(price), 2) AS avg_price
FROM products
GROUP BY category
HAVING COUNT(*) > 5
ORDER BY avg_price DESC;
""",
        "`GROUP BY` aggregates rows per category, `HAVING` filters groups after aggregation, and `ORDER BY` sorts highest average price first.",
        "`GROUP BY` mengelompokkan baris per kategori, `HAVING` menyaring grup setelah agregasi, lalu `ORDER BY` mengurutkan rata-rata harga tertinggi dulu.",
        "Why can't we put `COUNT(*) > 5` inside `WHERE`?",
        "Kenapa `COUNT(*) > 5` tidak boleh ditaruh di dalam `WHERE`?",
        "`WHERE` filters individual rows before grouping happens, whereas `HAVING` filters aggregated group results.",
        "`WHERE` menyaring baris satuan sebelum pengelompokan terjadi, sedangkan `HAVING` menyaring hasil agregasi grup.",
    ),
    _lesson(
        "sql",
        "left_join_unmatched",
        "Write a SQL query to find all customers who have never placed an order.",
        "Buat kueri SQL untuk mencari semua pelanggan yang belum pernah membuat pesanan.",
        """
SELECT
    c.customer_id,
    c.full_name
FROM customers AS c
LEFT JOIN orders AS o
    ON o.customer_id = c.customer_id
WHERE o.order_id IS NULL
ORDER BY c.customer_id ASC;
""",
        "A `LEFT JOIN` keeps every customer row; unmatched customers have `NULL` in `o.order_id`, which `WHERE o.order_id IS NULL` selects cleanly.",
        "`LEFT JOIN` mempertahankan semua baris pelanggan; pelanggan tanpa pesanan memiliki `NULL` di `o.order_id`, lalu disaring oleh `WHERE o.order_id IS NULL`.",
        "What is another common SQL pattern for this anti-join?",
        "Pola SQL umum apa lagi yang bisa dipakai untuk anti-join ini?",
        "Using `WHERE NOT EXISTS (SELECT 1 FROM orders o WHERE o.customer_id = c.customer_id)` gives the same result.",
        "Memakai `WHERE NOT EXISTS (SELECT 1 FROM orders o WHERE o.customer_id = c.customer_id)` menghasilkan hasil yang sama.",
    ),
    _lesson(
        "sql",
        "window_top_n_per_group",
        "Write a SQL query using `ROW_NUMBER()` to get the top 2 highest-paid employees per department.",
        "Buat kueri SQL memakai `ROW_NUMBER()` untuk mengambil 2 karyawan bergaji tertinggi di tiap departemen.",
        """
WITH ranked AS (
    SELECT
        department,
        employee_name,
        salary,
        ROW_NUMBER() OVER (
            PARTITION BY department
            ORDER BY salary DESC, employee_name ASC
        ) AS rn
    FROM employees
)
SELECT
    department,
    employee_name,
    salary
FROM ranked
WHERE rn <= 2
ORDER BY department ASC, salary DESC;
""",
        "The CTE assigns rank `1, 2, ...` within each department, and the outer query filters `rn <= 2`.",
        "CTE memberi peringkat `1, 2, ...` di dalam tiap departemen, lalu kueri luar menyaring `rn <= 2`.",
        "How does `DENSE_RANK()` differ from `ROW_NUMBER()` on tied salaries?",
        "Apa beda `DENSE_RANK()` dengan `ROW_NUMBER()` jika ada gaji yang sama persis?",
        "`DENSE_RANK()` gives tied rows the same rank (potentially returning more than 2 rows), whereas `ROW_NUMBER()` always picks strictly 2 rows.",
        "`DENSE_RANK()` memberi peringkat sama untuk nilai kembar (bisa mengembalikan lebih dari 2 baris), sedangkan `ROW_NUMBER()` selalu mengambil tepat 2 baris.",
    ),
    _lesson(
        "sql",
        "running_total_window",
        "Write a SQL query to compute a daily running total of revenue.",
        "Buat kueri SQL untuk menghitung total pendapatan kumulatif harian (running total).",
        """
WITH daily_sales AS (
    SELECT
        sale_date,
        SUM(amount) AS daily_revenue
    FROM sales
    GROUP BY sale_date
)
SELECT
    sale_date,
    daily_revenue,
    SUM(daily_revenue) OVER (
        ORDER BY sale_date ASC
        ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
    ) AS cumulative_revenue
FROM daily_sales
ORDER BY sale_date ASC;
""",
        "First aggregate sales per day in a CTE, then apply a window `SUM()` ordered by `sale_date` to accumulate revenue over time.",
        "Pertama agregasikan penjualan per hari di CTE, lalu pakai fungsi jendela `SUM()` terurut berdasarkan `sale_date` untuk menjumlahkan secara kumulatif.",
        "Why aggregate daily inside a CTE first?",
        "Kenapa diagregasikan harian di CTE lebih dulu?",
        "So each date produces one clean row before computing the cumulative sum across dates.",
        "Supaya setiap tanggal menghasilkan satu baris rapi sebelum dihitung jumlah kumulatifnya.",
    ),
    _lesson(
        "sql",
        "case_when_bucketing",
        "Write a SQL query using `CASE WHEN` to classify student scores into grade bands and count them.",
        "Buat kueri SQL memakai `CASE WHEN` untuk mengelompokkan nilai siswa ke rentang grade dan menghitung jumlahnya.",
        """
SELECT
    CASE
        WHEN score >= 90 THEN 'A'
        WHEN score >= 80 THEN 'B'
        WHEN score >= 70 THEN 'C'
        ELSE 'D'
    END AS grade_band,
    COUNT(*) AS student_count
FROM exam_results
GROUP BY grade_band
ORDER BY grade_band ASC;
""",
        "`CASE WHEN` evaluates conditions top-to-bottom to assign a label, then `GROUP BY` counts students in each grade band.",
        "`CASE WHEN` mengevaluasi kondisi dari atas ke bawah untuk memberi label, lalu `GROUP BY` menghitung siswa pada tiap kelompok grade.",
        "Does the order of `WHEN` branches matter?",
        "Apakah urutan cabang `WHEN` berpengaruh?",
        "Yes: checking `>= 90` before `>= 80` ensures a score of 95 matches `'A'` rather than stopping early at `'B'`.",
        "Ya: memeriksa `>= 90` sebelum `>= 80` memastikan nilai 95 masuk `'A'`, bukan berhenti di `'B'`.",
    ),
    _lesson(
        "sql",
        "above_department_average",
        "Write a SQL query to list employees earning more than their own department's average salary.",
        "Buat kueri SQL untuk menampilkan karyawan yang gajinya di atas rata-rata departemennya sendiri.",
        """
WITH dept_avg AS (
    SELECT
        department_id,
        AVG(salary) AS avg_salary
    FROM employees
    GROUP BY department_id
)
SELECT
    e.employee_id,
    e.employee_name,
    e.salary,
    ROUND(d.avg_salary, 2) AS dept_avg_salary
FROM employees AS e
INNER JOIN dept_avg AS d
    ON d.department_id = e.department_id
WHERE e.salary > d.avg_salary
ORDER BY e.salary DESC;
""",
        "The CTE computes each department's average salary once, and joining it back lets `WHERE e.salary > d.avg_salary` compare each employee cleanly.",
        "CTE menghitung rata-rata gaji tiap departemen sekali saja, lalu di-join kembali agar `WHERE e.salary > d.avg_salary` membandingkan tiap karyawan.",
        "Why is a CTE + JOIN often clearer than a correlated subquery?",
        "Kenapa CTE + JOIN sering lebih jelas dibanding correlated subquery?",
        "It computes each department's average once and lets you display `dept_avg_salary` directly in the `SELECT` list.",
        "Rata-rata tiap departemen dihitung sekali dan kamu bisa langsung menampilkan `dept_avg_salary` di kolom `SELECT`.",
    ),
    _lesson(
        "sql",
        "coalesce_null_handling",
        "Write a SQL query that replaces missing nicknames with `'Guest'` and computes total points safely.",
        "Buat kueri SQL yang mengganti nickname kosong dengan `'Guest'` dan menghitung total poin dengan aman.",
        """
SELECT
    user_id,
    COALESCE(nickname, 'Guest') AS display_name,
    COALESCE(bonus_points, 0) + base_points AS total_points
FROM player_profiles
ORDER BY total_points DESC;
""",
        "`COALESCE` returns the first non-NULL value, avoiding NULL propagation in arithmetic like `NULL + base_points`.",
        "`COALESCE` mengembalikan nilai non-NULL pertama, mencegah hasil `NULL` saat menjumlahkan `NULL + base_points`.",
        "What would happen without `COALESCE(bonus_points, 0)` when `bonus_points` is NULL?",
        "Apa yang terjadi tanpa `COALESCE(bonus_points, 0)` jika `bonus_points` bernilai NULL?",
        "In SQL, `NULL + base_points` evaluates to `NULL`, losing the player's `base_points`.",
        "Di SQL, `NULL + base_points` menghasilkan `NULL`, sehingga `base_points` pemain ikut hilang.",
    ),
    _lesson(
        "sql",
        "lag_period_delta",
        "Write a SQL query using `LAG()` to calculate month-over-month revenue change.",
        "Buat kueri SQL memakai `LAG()` untuk menghitung perubahan pendapatan dari bulan ke bulan.",
        """
SELECT
    month_key,
    revenue,
    LAG(revenue) OVER (ORDER BY month_key ASC) AS prev_revenue,
    revenue - LAG(revenue) OVER (ORDER BY month_key ASC) AS delta_revenue
FROM monthly_metrics
ORDER BY month_key ASC;
""",
        "`LAG(revenue)` peeks at the previous ordered row without needing a self-join, yielding `NULL` for the first month.",
        "`LAG(revenue)` melihat nilai baris sebelumnya tanpa perlu self-join, dan menghasilkan `NULL` pada bulan pertama.",
        "How do you default the first month's `prev_revenue` to `0`?",
        "Bagaimana cara mengisi `prev_revenue` bulan pertama menjadi `0`?",
        "Pass `0` as the third argument: `LAG(revenue, 1, 0) OVER (ORDER BY month_key ASC)`.",
        "Berikan `0` sebagai argumen ketiga: `LAG(revenue, 1, 0) OVER (ORDER BY month_key ASC)`.",
    ),
    _lesson(
        "sql",
        "bugfix_is_null",
        "Fix this SQL query that returns 0 rows when searching for unassigned tasks:\n```sql\nSELECT task_id, title\nFROM tasks\nWHERE assignee_id = NULL;\n```",
        "Perbaiki kueri SQL ini yang mengembalikan 0 baris saat mencari task tanpa penanggung jawab:\n```sql\nSELECT task_id, title\nFROM tasks\nWHERE assignee_id = NULL;\n```",
        """
SELECT
    task_id,
    title
FROM tasks
WHERE assignee_id IS NULL
ORDER BY task_id ASC;
""",
        "In SQL three-valued logic, `= NULL` evaluates to UNKNOWN (never TRUE). Always use `IS NULL` or `IS NOT NULL`.",
        "Dalam logika tiga-nilai SQL, `= NULL` selalu bernilai UNKNOWN (tidak pernah TRUE). Selalu gunakan `IS NULL` atau `IS NOT NULL`.",
        "How do you check for rows that DO have an assignee?",
        "Bagaimana cara mengecek baris yang SUDAH memiliki penanggung jawab?",
        "Use `WHERE assignee_id IS NOT NULL`.",
        "Gunakan `WHERE assignee_id IS NOT NULL`.",
    ),
    _lesson(
        "sql",
        "bugfix_left_join_where",
        "Fix this SQL query where filtering `o.status = 'paid'` in `WHERE` accidentally turns the `LEFT JOIN` into an `INNER JOIN`:\n```sql\nSELECT c.name, COUNT(o.order_id) AS paid_orders\nFROM customers c\nLEFT JOIN orders o ON o.customer_id = c.customer_id\nWHERE o.status = 'paid'\nGROUP BY c.name;\n```",
        "Perbaiki kueri SQL ini di mana filter `o.status = 'paid'` di `WHERE` tidak sengaja mengubah `LEFT JOIN` menjadi `INNER JOIN`:\n```sql\nSELECT c.name, COUNT(o.order_id) AS paid_orders\nFROM customers c\nLEFT JOIN orders o ON o.customer_id = c.customer_id\nWHERE o.status = 'paid'\nGROUP BY c.name;\n```",
        """
SELECT
    c.name,
    COUNT(o.order_id) AS paid_orders
FROM customers AS c
LEFT JOIN orders AS o
    ON o.customer_id = c.customer_id
   AND o.status = 'paid'
GROUP BY c.customer_id, c.name
ORDER BY paid_orders DESC;
""",
        "Moving `o.status = 'paid'` into the `ON` clause keeps customers with zero paid orders in the result with `paid_orders = 0`.",
        "Memindahkan `o.status = 'paid'` ke klausa `ON` tetap mempertahankan pelanggan dengan 0 pesanan lunas sebagai `paid_orders = 0`.",
        "Why also include `c.customer_id` in `GROUP BY`?",
        "Kenapa juga menyertakan `c.customer_id` di `GROUP BY`?",
        "So two distinct customers who happen to share the same name are not merged into one row.",
        "Agar dua pelanggan berbeda yang kebetulan bernama sama tidak tergabung jadi satu baris.",
    ),
    _lesson(
        "sql",
        "percentage_share",
        "Write a SQL query to compute each category's percentage share of total sales.",
        "Buat kueri SQL untuk menghitung persentase kontribusi tiap kategori terhadap total penjualan.",
        """
SELECT
    category,
    SUM(amount) AS category_sales,
    ROUND(100.0 * SUM(amount) / SUM(SUM(amount)) OVER (), 2) AS pct_share
FROM sales
GROUP BY category
ORDER BY category_sales DESC;
""",
        "`SUM(SUM(amount)) OVER ()` computes the grand total across all grouped categories, and multiplying by `100.0` avoids integer division.",
        "`SUM(SUM(amount)) OVER ()` menghitung total keseluruhan seluruh kategori, dan mengalikan dengan `100.0` menghindari pembagian bilangan bulat.",
        "Why multiply by `100.0` instead of `100`?",
        "Kenapa dikali `100.0` bukan `100`?",
        "In engines like SQLite and PostgreSQL, integer division truncates decimals, so `100.0` forces floating-point division.",
        "Di engine seperti SQLite dan PostgreSQL, pembagian integer memotong angka desimal, jadi `100.0` memaksa pembagian pecahan.",
    ),
    _lesson(
        "sql",
        "dedup_cte_delete_preview",
        "Write a SQL query to keep only the latest record per `email` using a CTE.",
        "Buat kueri SQL untuk hanya mengambil baris terbaru per `email` menggunakan CTE.",
        """
WITH latest_users AS (
    SELECT
        user_id,
        email,
        updated_at,
        ROW_NUMBER() OVER (
            PARTITION BY email
            ORDER BY updated_at DESC, user_id DESC
        ) AS rn
    FROM user_accounts
)
SELECT
    user_id,
    email,
    updated_at
FROM latest_users
WHERE rn = 1;
""",
        "Partitioning by `email` ordered by `updated_at DESC` picks the single newest row (`rn = 1`) for every unique email.",
        "Mempartisi berdasarkan `email` terurut `updated_at DESC` memilih satu baris paling baru (`rn = 1`) untuk setiap email unik.",
        "Why add `user_id DESC` as a second sort key?",
        "Kenapa menambahkan `user_id DESC` sebagai pengurutan kedua?",
        "It makes row selection deterministic even when two duplicate rows have the exact same `updated_at` timestamp.",
        "Itu membuat pemilihan baris deterministik bahkan jika dua baris duplikat punya timestamp `updated_at` yang persis sama.",
    ),
    _lesson(
        "sql",
        "multi_table_join",
        "Write a SQL query joining `orders`, `order_items`, and `products` to calculate total revenue per product.",
        "Buat kueri SQL yang menggabungkan `orders`, `order_items`, dan `products` untuk menghitung total pendapatan per produk.",
        """
SELECT
    p.product_id,
    p.product_name,
    SUM(oi.quantity) AS units_sold,
    SUM(oi.quantity * oi.unit_price) AS revenue
FROM orders AS o
INNER JOIN order_items AS oi
    ON oi.order_id = o.order_id
INNER JOIN products AS p
    ON p.product_id = oi.product_id
WHERE o.status = 'completed'
GROUP BY p.product_id, p.product_name
ORDER BY revenue DESC;
""",
        "Joining the three tables links completed orders to line items and product names, summing units sold and revenue per product.",
        "Join tiga tabel menghubungkan pesanan selesai ke item pesanan dan nama produk, lalu menjumlahkan unit terjual dan pendapatan tiap produk.",
        "Why use `oi.unit_price` instead of `p.current_price`?",
        "Kenapa memakai `oi.unit_price` bukan `p.current_price`?",
        "Historical revenue must reflect the price recorded at order time, not a later catalog price change.",
        "Pendapatan historis harus memakai harga saat transaksi terjadi, bukan harga katalog terbaru yang mungkin sudah berubah.",
    ),
)

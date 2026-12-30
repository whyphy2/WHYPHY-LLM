"""Autoregressive KV-cache generation and multi-turn ChatSession with sliding context."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn.functional as F

from mini_llm.data import DEFAULT_SYSTEM_PROMPT, format_chat_prompt_ids
from mini_llm.device import synchronize_device
from mini_llm.model import MiniLLM
from mini_llm.tokenizer import BOS_ID, EOS_ID, EOT_ID, BPETokenizer

DEFAULT_CODE_SYSTEM_PROMPT = (
    "You are WHYPHY-LLM, a compact coding assistant for Python, JavaScript, TypeScript, and SQL."
)


def resolve_system_prompt(
    explicit: str | None,
    checkpoint_prompt: str | None,
    tokenizer: BPETokenizer,
) -> str:
    """Resolve chat system prompt: explicit CLI flag > checkpoint metadata > tokenizer mode default."""
    if explicit:
        return explicit
    if checkpoint_prompt:
        return checkpoint_prompt
    if tokenizer.pretoken_mode == "code":
        return DEFAULT_CODE_SYSTEM_PROMPT
    return DEFAULT_SYSTEM_PROMPT


@dataclass
class StepInspectSnapshot:
    step_idx: int
    chosen_id: int
    entropy: float
    top5: list[tuple[int, float, float]]  # (token_id, prob, logit)


@dataclass
class GenerationResult:
    text: str
    token_ids: list[int]
    prompt_tokens: int
    generated_tokens: int
    elapsed_sec: float
    tokens_per_sec: float
    stopped_by: str
    mean_top1_prob: float = 0.0
    first_token_top5: list[tuple[int, float, float]] | None = None
    most_uncertain_step: StepInspectSnapshot | None = None


def sample_next_token(
    logits_1d: torch.Tensor,
    temperature: float = 0.8,
    top_k: int = 40,
    top_p: float = 0.9,
    generator: torch.Generator | None = None,
    collect_inspect: bool = False,
) -> tuple[int, float, float, list[tuple[int, float, float]]]:
    """Sample one next token ID from 1D logits `(vocab_size,)` with optional inspection stats."""
    raw_logits = logits_1d.detach().float()
    raw_probs = F.softmax(raw_logits, dim=-1)

    top1_prob = float(raw_probs.max().item())
    entropy = 0.0
    top5: list[tuple[int, float, float]] = []
    if collect_inspect:
        entropy = float(-(raw_probs * raw_probs.clamp_min(1e-12).log()).sum().item())
        k = min(5, raw_logits.numel())
        vals, idxs = torch.topk(raw_probs, k=k)
        for p, idx in zip(vals.tolist(), idxs.tolist(), strict=True):
            top5.append((int(idx), float(p), float(raw_logits[idx].item())))

    if temperature <= 0.0:
        return int(raw_logits.argmax().item()), top1_prob, entropy, top5

    scaled = raw_logits / float(temperature)

    if 0 < top_k < scaled.numel():
        kth_val = torch.topk(scaled, k=top_k).values[-1]
        scaled = scaled.masked_fill(scaled < kth_val, float("-inf"))

    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(scaled, descending=True)
        sorted_probs = F.softmax(sorted_logits, dim=-1)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)
        remove_mask = cum_probs > top_p
        # Shift right so the first token crossing top_p is kept (and rank 0 is always kept)
        remove_mask[1:] = remove_mask[:-1].clone()
        remove_mask[0] = False
        scaled = scaled.clone()
        scaled[sorted_indices[remove_mask]] = float("-inf")

    probs = F.softmax(scaled, dim=-1)
    # Handle generator device cleanly (CPU generator works reliably across MPS/CPU)
    if generator is not None and probs.device.type != "cpu":
        chosen = int(torch.multinomial(probs.cpu(), num_samples=1, generator=generator).item())
    else:
        chosen = int(torch.multinomial(probs, num_samples=1, generator=generator).item())
    return chosen, top1_prob, entropy, top5


@torch.no_grad()
def generate_tokens(
    model: MiniLLM,
    tokenizer: BPETokenizer,
    prompt_ids: list[int],
    max_new_tokens: int = 160,
    temperature: float = 0.8,
    top_k: int = 40,
    top_p: float = 0.9,
    stop_ids: tuple[int, ...] = (EOS_ID,),
    device: str | torch.device = "cpu",
    seed: int | None = None,
    collect_inspect: bool = False,
    on_token: Callable[[str], None] | None = None,
) -> GenerationResult:
    """Autoregressive KV-cache token generation with optional streaming callback & stats."""
    target_device = torch.device(device)
    model.eval()

    max_ctx = model.config.max_seq_len
    if not prompt_ids:
        prompt_ids = [BOS_ID]
    if len(prompt_ids) >= max_ctx:
        # Leave room for at least 1 generated token
        prompt_ids = prompt_ids[-(max_ctx - 1) :]

    gen: torch.Generator | None = None
    if seed is not None:
        gen = torch.Generator(device="cpu")
        gen.manual_seed(seed)

    cache = model.create_kv_cache()
    prompt_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=target_device)

    synchronize_device(target_device)
    t0 = time.perf_counter()

    out = model(prompt_tensor, kv_cache=cache)
    next_logits = out.logits[0, -1]

    generated: list[int] = []
    top1_probs: list[float] = []
    first_top5: list[tuple[int, float, float]] | None = None
    most_uncertain: StepInspectSnapshot | None = None
    stopped_by = "max_tokens"
    emitted_text = ""

    stop_set = set(stop_ids)
    valid_vocab = tokenizer.vocab_size
    for step_idx in range(max_new_tokens):
        if next_logits.numel() > valid_vocab:
            next_logits = next_logits.clone()
            next_logits[valid_vocab:] = float("-inf")
        next_id, top1_p, ent, top5 = sample_next_token(
            next_logits,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            generator=gen,
            collect_inspect=collect_inspect,
        )
        top1_probs.append(top1_p)
        if collect_inspect:
            if step_idx == 0:
                first_top5 = top5
            if most_uncertain is None or ent > most_uncertain.entropy:
                most_uncertain = StepInspectSnapshot(
                    step_idx=step_idx,
                    chosen_id=next_id,
                    entropy=ent,
                    top5=top5,
                )

        if next_id in stop_set:
            stopped_by = "eot" if next_id == EOT_ID else "eos"
            break

        generated.append(next_id)
        if on_token is not None:
            full_decoded = tokenizer.decode(generated, skip_special=True)
            delta = full_decoded[len(emitted_text) :]
            if delta:
                on_token(delta)
                emitted_text = full_decoded

        if cache.seq_len >= max_ctx:
            stopped_by = "max_seq_len"
            break

        next_tensor = torch.tensor([[next_id]], dtype=torch.long, device=target_device)
        out = model(next_tensor, kv_cache=cache)
        next_logits = out.logits[0, -1]

    synchronize_device(target_device)
    elapsed = max(1e-6, time.perf_counter() - t0)
    final_text = tokenizer.decode(generated, skip_special=True)
    mean_top1 = sum(top1_probs) / max(1, len(top1_probs))

    return GenerationResult(
        text=final_text,
        token_ids=generated,
        prompt_tokens=len(prompt_ids),
        generated_tokens=len(generated),
        elapsed_sec=elapsed,
        tokens_per_sec=float(len(generated)) / elapsed,
        stopped_by=stopped_by,
        mean_top1_prob=mean_top1,
        first_token_top5=first_top5,
        most_uncertain_step=most_uncertain,
    )


def generate_completion(
    model: MiniLLM,
    tokenizer: BPETokenizer,
    prompt: str,
    max_new_tokens: int = 160,
    temperature: float = 0.8,
    top_k: int = 40,
    top_p: float = 0.9,
    device: str | torch.device = "cpu",
    seed: int | None = None,
    add_bos: bool = True,
    on_token: Callable[[str], None] | None = None,
) -> GenerationResult:
    """Base-model text completion prepending `<|bos|>` to match pretraining serialization."""
    ids = tokenizer.encode(prompt, allow_special=False)
    if add_bos:
        ids = [BOS_ID, *ids]
    return generate_tokens(
        model=model,
        tokenizer=tokenizer,
        prompt_ids=ids,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        stop_ids=(EOS_ID,),
        device=device,
        seed=seed,
        on_token=on_token,
    )


def generate_fim(
    model: MiniLLM,
    tokenizer: BPETokenizer,
    prefix: str,
    suffix: str,
    max_new_tokens: int = 160,
    temperature: float = 0.2,
    top_k: int = 40,
    top_p: float = 0.9,
    device: str | torch.device = "cpu",
    seed: int | None = None,
    on_token: Callable[[str], None] | None = None,
) -> GenerationResult:
    """Fill-in-the-Middle (PSM) code completion preserving `[BOS, FIM_PREFIX, ..., FIM_SUFFIX, ..., FIM_MIDDLE]`."""
    fim_prefix_id = tokenizer.fim_prefix_id
    fim_suffix_id = tokenizer.fim_suffix_id
    fim_middle_id = tokenizer.fim_middle_id

    prefix_ids = tokenizer.encode(prefix, allow_special=False)
    suffix_ids = tokenizer.encode(suffix, allow_special=False)

    # Reserve 4 control tokens + generation room while always preserving the cursor neighborhood
    max_ctx = model.config.max_seq_len
    reserve_gen = min(max_new_tokens, max(16, max_ctx // 4))
    max_body = max(4, max_ctx - 4 - reserve_gen)
    if len(prefix_ids) + len(suffix_ids) > max_body:
        # Prioritize keeping tokens closest to the cursor: tail of prefix & head of suffix
        prefix_budget = min(len(prefix_ids), max(max_body // 2, max_body - len(suffix_ids)))
        suffix_budget = max_body - prefix_budget
        prefix_ids = prefix_ids[-prefix_budget:] if prefix_budget > 0 else []
        suffix_ids = suffix_ids[:suffix_budget] if suffix_budget > 0 else []

    prompt_ids = [BOS_ID, fim_prefix_id, *prefix_ids, fim_suffix_id, *suffix_ids, fim_middle_id]
    avail_new = max(1, min(max_new_tokens, max_ctx - len(prompt_ids)))
    return generate_tokens(
        model=model,
        tokenizer=tokenizer,
        prompt_ids=prompt_ids,
        max_new_tokens=avail_new,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        stop_ids=(EOS_ID, EOT_ID, fim_prefix_id, fim_suffix_id, fim_middle_id),
        device=device,
        seed=seed,
        on_token=on_token,
    )


class ChatSession:
    """Stateful multi-turn chat manager with sliding-turn context eviction."""

    def __init__(
        self,
        model: MiniLLM,
        tokenizer: BPETokenizer,
        device: str | torch.device = "cpu",
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        max_new_tokens: int = 180,
        temperature: float = 0.7,
        top_k: int = 40,
        top_p: float = 0.9,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.device = torch.device(device)
        self.system_prompt = system_prompt
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_k = top_k
        self.top_p = top_p
        self.history: list[tuple[str, str]] = []

    def reset(self) -> None:
        self.history.clear()

    def send(
        self,
        user_message: str,
        collect_inspect: bool = False,
        seed: int | None = None,
        on_token: Callable[[str], None] | None = None,
    ) -> tuple[GenerationResult, int]:
        """Send one user message, trimming oldest turns if context exceeds `max_seq_len`."""
        max_ctx = self.model.config.max_seq_len
        reserve_tokens = min(64, max(16, self.max_new_tokens // 2))
        trimmed_turns = 0

        prompt_ids = format_chat_prompt_ids(
            self.tokenizer, self.history, user_message, system_prompt=self.system_prompt
        )
        while len(prompt_ids) + reserve_tokens > max_ctx and self.history:
            self.history.pop(0)
            trimmed_turns += 1
            prompt_ids = format_chat_prompt_ids(
                self.tokenizer, self.history, user_message, system_prompt=self.system_prompt
            )

        avail_new = max(1, min(self.max_new_tokens, max_ctx - len(prompt_ids)))
        result = generate_tokens(
            model=self.model,
            tokenizer=self.tokenizer,
            prompt_ids=prompt_ids,
            max_new_tokens=avail_new,
            temperature=self.temperature,
            top_k=self.top_k,
            top_p=self.top_p,
            stop_ids=(EOT_ID, EOS_ID),
            device=self.device,
            seed=seed,
            collect_inspect=collect_inspect,
            on_token=on_token,
        )
        self.history.append((user_message, result.text.strip()))
        return result, trimmed_turns

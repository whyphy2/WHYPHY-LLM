"""Model, training, and SFT configuration presets for mini-llm."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class ModelConfig:
    """Architecture hyperparameters for the memory-efficient Mini-LLM."""

    name: str
    vocab_size: int
    d_model: int
    n_layers: int
    n_heads: int
    n_kv_heads: int
    d_ff: int
    max_seq_len: int
    rope_theta: float = 10000.0
    norm_eps: float = 1e-6
    dropout: float = 0.0
    qk_norm: bool = False

    def __post_init__(self) -> None:
        if self.vocab_size <= 263:
            raise ValueError(f"vocab_size must be > 263 (7 special + 256 bytes), got {self.vocab_size}")
        if self.d_model <= 0 or self.n_layers <= 0 or self.d_ff <= 0 or self.max_seq_len <= 0:
            raise ValueError("Model dimensions must be strictly positive")
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})")
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})")
        if (self.d_model // self.n_heads) % 2 != 0:
            raise ValueError("head_dim must be even for RoPE")
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError(f"dropout must be in [0, 1), got {self.dropout}")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def kv_dim(self) -> int:
        return self.n_kv_heads * self.head_dim

    def expected_param_count(self) -> int:
        """Exact parameter count assuming weight tying and bias=False everywhere."""
        emb = self.vocab_size * self.d_model
        attn_per_layer = 2 * self.d_model * self.d_model + 2 * self.d_model * self.kv_dim
        mlp_per_layer = 3 * self.d_model * self.d_ff
        norms_per_layer = 2 * self.d_model + (2 * self.head_dim if self.qk_norm else 0)
        per_layer = attn_per_layer + mlp_per_layer + norms_per_layer
        return emb + self.n_layers * per_layer + self.d_model

    def kv_cache_bytes(self, seq_len: int | None = None, bytes_per_elem: int = 2) -> int:
        """Memory footprint of K+V cache across all layers for batch_size=1."""
        length = self.max_seq_len if seq_len is None else seq_len
        return self.n_layers * 2 * length * self.n_kv_heads * self.head_dim * bytes_per_elem

    def with_dropout(self, dropout: float) -> ModelConfig:
        data = self.to_dict()
        data["dropout"] = float(dropout)
        return ModelConfig.from_dict(data)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to plain Python primitives safe for torch.load(weights_only=True)."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ModelConfig:
        return cls(
            name=str(data["name"]),
            vocab_size=int(data["vocab_size"]),
            d_model=int(data["d_model"]),
            n_layers=int(data["n_layers"]),
            n_heads=int(data["n_heads"]),
            n_kv_heads=int(data["n_kv_heads"]),
            d_ff=int(data["d_ff"]),
            max_seq_len=int(data["max_seq_len"]),
            rope_theta=float(data.get("rope_theta", 10000.0)),
            norm_eps=float(data.get("norm_eps", 1e-6)),
            dropout=float(data.get("dropout", 0.0)),
            qk_norm=bool(data.get("qk_norm", False)),
        )


@dataclass(frozen=True)
class TrainConfig:
    """Stage 1 pretraining hyperparameters (token-budgeted)."""

    token_budget: int
    micro_batch_size: int
    grad_accum_steps: int
    seq_len: int
    lr: float
    min_lr_ratio: float = 0.1
    warmup_ratio: float = 0.05
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    eval_interval: int = 100
    eval_batches: int = 20
    log_interval: int = 10
    save_interval: int = 100
    seed: int = 42
    dropout: float = 0.0

    @property
    def tokens_per_step(self) -> int:
        return self.micro_batch_size * self.grad_accum_steps * self.seq_len

    @property
    def max_steps(self) -> int:
        return max(1, self.token_budget // self.tokens_per_step)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SFTConfig:
    """Stage 2 supervised fine-tuning hyperparameters."""

    epochs: int
    micro_batch_size: int
    grad_accum_steps: int
    lr: float
    min_lr_ratio: float = 0.1
    warmup_ratio: float = 0.05
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    dropout: float = 0.05
    eval_interval: int = 100
    eval_batches: int = 20
    log_interval: int = 10
    save_interval: int = 100
    seed: int = 42

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


MODEL_PRESETS: dict[str, ModelConfig] = {
    "micro": ModelConfig(
        name="micro",
        vocab_size=1024,
        d_model=128,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        d_ff=352,
        max_seq_len=128,
    ),
    "tiny": ModelConfig(
        name="tiny",
        vocab_size=4096,
        d_model=256,
        n_layers=6,
        n_heads=8,
        n_kv_heads=2,
        d_ff=688,
        max_seq_len=512,
    ),
    "small": ModelConfig(
        name="small",
        vocab_size=4096,
        d_model=384,
        n_layers=8,
        n_heads=6,
        n_kv_heads=2,
        d_ff=1024,
        max_seq_len=512,
    ),
    "code-micro": ModelConfig(
        name="code-micro",
        vocab_size=1024,
        d_model=128,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        d_ff=352,
        max_seq_len=256,
        qk_norm=True,
    ),
    "code-nano": ModelConfig(
        name="code-nano",
        vocab_size=4096,
        d_model=192,
        n_layers=4,
        n_heads=6,
        n_kv_heads=2,
        d_ff=512,
        max_seq_len=512,
        qk_norm=True,
    ),
    "code-tiny": ModelConfig(
        name="code-tiny",
        vocab_size=4096,
        d_model=256,
        n_layers=6,
        n_heads=8,
        n_kv_heads=2,
        d_ff=688,
        max_seq_len=768,
        qk_norm=True,
    ),
}

TRAIN_PRESETS: dict[str, TrainConfig] = {
    "micro": TrainConfig(
        token_budget=102_400,
        micro_batch_size=8,
        grad_accum_steps=1,
        seq_len=128,
        lr=1e-3,
        eval_interval=25,
        eval_batches=4,
        log_interval=10,
        save_interval=50,
    ),
    "tiny": TrainConfig(
        token_budget=12_000_000,
        micro_batch_size=8,
        grad_accum_steps=4,
        seq_len=512,
        lr=8e-4,
        eval_interval=100,
        eval_batches=16,
        log_interval=20,
        save_interval=100,
    ),
    "small": TrainConfig(
        token_budget=45_000_000,
        micro_batch_size=8,
        grad_accum_steps=4,
        seq_len=512,
        lr=6e-4,
        eval_interval=200,
        eval_batches=20,
        log_interval=25,
        save_interval=200,
    ),
    "code-micro": TrainConfig(
        token_budget=102_400,
        micro_batch_size=4,
        grad_accum_steps=1,
        seq_len=128,
        lr=1e-3,
        eval_interval=25,
        eval_batches=4,
        log_interval=10,
        save_interval=50,
    ),
    "code-nano": TrainConfig(
        token_budget=6_000_000,
        micro_batch_size=8,
        grad_accum_steps=2,
        seq_len=512,
        lr=1e-3,
        eval_interval=100,
        eval_batches=16,
        log_interval=20,
        save_interval=100,
    ),
    "code-tiny": TrainConfig(
        token_budget=12_000_000,
        micro_batch_size=4,
        grad_accum_steps=4,
        seq_len=768,
        lr=8e-4,
        eval_interval=100,
        eval_batches=16,
        log_interval=20,
        save_interval=100,
    ),
}

SFT_PRESETS: dict[str, SFTConfig] = {
    "micro": SFTConfig(
        epochs=2,
        micro_batch_size=4,
        grad_accum_steps=1,
        lr=3e-4,
        eval_interval=10,
        eval_batches=4,
        log_interval=5,
        save_interval=20,
    ),
    "tiny": SFTConfig(
        epochs=2,
        micro_batch_size=8,
        grad_accum_steps=2,
        lr=1.5e-4,
        eval_interval=100,
        eval_batches=16,
        log_interval=20,
        save_interval=100,
    ),
    "small": SFTConfig(
        epochs=2,
        micro_batch_size=8,
        grad_accum_steps=2,
        lr=1.0e-4,
        eval_interval=150,
        eval_batches=20,
        log_interval=25,
        save_interval=150,
    ),
    "code-micro": SFTConfig(
        epochs=2,
        micro_batch_size=4,
        grad_accum_steps=1,
        lr=3e-4,
        eval_interval=10,
        eval_batches=4,
        log_interval=5,
        save_interval=20,
    ),
    "code-nano": SFTConfig(
        epochs=2,
        micro_batch_size=8,
        grad_accum_steps=2,
        lr=2.0e-4,
        eval_interval=100,
        eval_batches=16,
        log_interval=20,
        save_interval=100,
    ),
    "code-tiny": SFTConfig(
        epochs=2,
        micro_batch_size=4,
        grad_accum_steps=4,
        lr=1.5e-4,
        eval_interval=100,
        eval_batches=16,
        log_interval=20,
        save_interval=100,
    ),
}


def get_preset(name: str) -> tuple[ModelConfig, TrainConfig, SFTConfig]:
    """Return (ModelConfig, TrainConfig, SFTConfig) for a named preset."""
    key = name.lower().strip()
    if key not in MODEL_PRESETS:
        valid = ", ".join(sorted(MODEL_PRESETS))
        raise ValueError(f"Unknown preset '{name}'. Choose from: {valid}")
    return MODEL_PRESETS[key], TRAIN_PRESETS[key], SFT_PRESETS[key]

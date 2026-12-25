"""A BERT encoder in plain PyTorch, and the retrieval, reranking and classification models built on it.

The parameter names follow Hugging Face's, so published checkpoints load without conversion.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TypeVar

import torch
from safetensors.torch import load_file, save_file
from torch import Tensor, nn
from torch.nn import functional as F

CLS, SEP = 101, 102  # Token ids in BERT's uncased vocabulary.


@dataclass(frozen=True)
class Config:
    vocab_size: int = 30522
    hidden_size: int = 384
    num_hidden_layers: int = 6
    num_attention_heads: int = 12
    intermediate_size: int = 1536
    max_position_embeddings: int = 512
    type_vocab_size: int = 2
    hidden_dropout_prob: float = 0.1
    layer_norm_eps: float = 1e-12

    @classmethod
    def read(cls, folder: Path) -> Config:
        found = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        return cls(**{k: v for k, v in found.items() if k in cls.__dataclass_fields__})


class Block(nn.Module):
    """Self-attention and a feed-forward network, each followed by a residual connection and normalization."""

    def __init__(self, c: Config) -> None:
        super().__init__()
        self.heads, self.dropout = c.num_attention_heads, c.hidden_dropout_prob
        self.query, self.key, self.value = (nn.Linear(c.hidden_size, c.hidden_size) for _ in range(3))
        self.attention_out, self.attention_norm = nn.Linear(c.hidden_size, c.hidden_size), nn.LayerNorm(c.hidden_size, c.layer_norm_eps)
        self.expand, self.contract = nn.Linear(c.hidden_size, c.intermediate_size), nn.Linear(c.intermediate_size, c.hidden_size)
        self.norm = nn.LayerNorm(c.hidden_size, c.layer_norm_eps)

    def forward(self, x: Tensor, mask: Tensor) -> Tensor:
        n, length, width = x.shape
        q, k, v = (f(x).view(n, length, self.heads, width // self.heads).transpose(1, 2) for f in (self.query, self.key, self.value))
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=self.dropout if self.training else 0.0)
        a = self.attention_out(a.transpose(1, 2).reshape(n, length, width))
        x = self.attention_norm(x + F.dropout(a, self.dropout, self.training))
        h = self.contract(F.gelu(self.expand(x)))
        return self.norm(x + F.dropout(h, self.dropout, self.training))


class Encoder(nn.Module):
    def __init__(self, c: Config) -> None:
        super().__init__()
        self.config = c
        self.words = nn.Embedding(c.vocab_size, c.hidden_size, padding_idx=0)
        self.positions = nn.Embedding(c.max_position_embeddings, c.hidden_size)
        self.types = nn.Embedding(c.type_vocab_size, c.hidden_size)
        self.norm = nn.LayerNorm(c.hidden_size, c.layer_norm_eps)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.num_hidden_layers))

    def forward(self, ids: Tensor, mask: Tensor, types: Tensor | None = None) -> Tensor:
        """Contextual vectors for a batch of token ids. The mask is 1 for tokens and 0 for padding."""
        x = self.words(ids) + self.positions.weight[: ids.shape[1]] + self.types(torch.zeros_like(ids) if types is None else types)
        x = F.dropout(self.norm(x), self.config.hidden_dropout_prob, self.training)
        attention = mask[:, None, None, :].bool()
        for block in self.blocks:
            x = block(x, attention)
        return x


def average(vectors: Tensor, mask: Tensor) -> Tensor:
    """Mean of the token vectors of each text, in full precision."""
    weights = mask[..., None].float()
    return (vectors.float() * weights).sum(1) / weights.sum(1).clamp(min=1)


class Retriever(nn.Module):
    """Maps a text to a unit vector. Texts that answer each other end up close together."""

    def __init__(self, c: Config) -> None:
        super().__init__()
        self.encoder = Encoder(c)

    def forward(self, ids: Tensor, mask: Tensor) -> Tensor:
        return F.normalize(average(self.encoder(ids, mask), mask), dim=-1)


class Labeler(nn.Module):
    """Sorts a text into classes, from the mean of its token vectors.

    The first token, which is more common for this, is a poor start here: in the MiniLM checkpoint it is almost the same
    for every text (cosine 0.998).
    """

    def __init__(self, c: Config, outputs: int = 3) -> None:
        super().__init__()
        self.encoder, self.head = Encoder(c), nn.Linear(c.hidden_size, outputs)

    def forward(self, ids: Tensor, mask: Tensor) -> Tensor:
        x = average(self.encoder(ids, mask), mask)
        with torch.autocast("cpu", enabled=False):
            return self.head(F.dropout(x, self.encoder.config.hidden_dropout_prob, self.training))


class Reranker(nn.Module):
    """Scores how well a document answers a question, from the first token of the pair."""

    def __init__(self, c: Config) -> None:
        super().__init__()
        self.encoder, self.pooler = Encoder(c), nn.Linear(c.hidden_size, c.hidden_size)
        self.head = nn.Linear(c.hidden_size, 1)

    def forward(self, ids: Tensor, mask: Tensor, types: Tensor) -> Tensor:
        x = torch.tanh(self.pooler(self.encoder(ids, mask, types)[:, 0]))
        return self.head(F.dropout(x, self.encoder.config.hidden_dropout_prob, self.training)).float()


_NAMES = {
    "embeddings.word_embeddings": "encoder.words", "embeddings.position_embeddings": "encoder.positions",
    "embeddings.token_type_embeddings": "encoder.types", "embeddings.LayerNorm": "encoder.norm", "pooler.dense": "pooler", "classifier": "head",
}  # fmt: skip
_LAYER_NAMES = {
    "attention.self.query": "query", "attention.self.key": "key", "attention.self.value": "value", "attention.output.dense": "attention_out",
    "attention.output.LayerNorm": "attention_norm", "intermediate.dense": "expand", "output.dense": "contract", "output.LayerNorm": "norm",
}  # fmt: skip


def _our_name(name: str) -> str | None:
    name = name.removeprefix("bert.").replace("LayerNorm.gamma", "LayerNorm.weight").replace("LayerNorm.beta", "LayerNorm.bias")
    module, _, kind = name.rpartition(".")
    if module.startswith("encoder.layer."):
        _, _, number, rest = module.split(".", 3)
        return f"encoder.blocks.{number}.{_LAYER_NAMES[rest]}.{kind}" if rest in _LAYER_NAMES else None
    return f"{_NAMES[module]}.{kind}" if module in _NAMES else None


M = TypeVar("M", Retriever, Reranker, Labeler)


def load(kind: type[M], folder: Path) -> M:
    """Loads a model from a folder written by save() or downloaded from Hugging Face. A missing head stays random."""
    model = kind(Config.read(folder))
    if (folder / "model.safetensors").exists():
        state = load_file(folder / "model.safetensors")
    else:
        state = torch.load(folder / "pytorch_model.bin", map_location="cpu", weights_only=True)
    ours = model.state_dict()
    renamed = {new: value for old, value in state.items() if (new := old if old in ours else _our_name(old)) in ours}
    renamed = {k: v for k, v in renamed.items() if v.shape == ours[k].shape}
    missing = [k for k in ours if k not in renamed and not k.startswith(("head.", "pooler."))]
    if missing:
        raise ValueError(f"{folder} lacks weights for {missing[:3]}")
    model.load_state_dict(renamed, strict=False)
    return model


def save(model: Retriever | Reranker | Labeler, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, folder / "model.safetensors")
    (folder / "config.json").write_text(json.dumps(asdict(model.encoder.config), indent=2) + "\n", encoding="utf-8")

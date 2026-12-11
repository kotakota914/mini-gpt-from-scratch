from dataclasses import dataclass

import torch
from torch import nn

from attention import MultiHeadSelfAttention
from embedding import TokenPositionEmbedding


@dataclass(frozen=True)
class GPTConfig:
    vocab_size: int
    block_size: int = 24
    embed_dim: int = 48
    num_heads: int = 4
    num_layers: int = 2
    dropout: float = 0.1


def get_device() -> torch.device:
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


class FeedForward(nn.Module):
    """各文字のベクトルに、同じ小さなネットワークを適用する。"""

    def __init__(self, embed_dim: int, dropout: float) -> None:
        super().__init__()
        hidden_dim = 4 * embed_dim
        self.layers = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class TransformerBlock(nn.Module):
    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.attention = MultiHeadSelfAttention(config.embed_dim, config.num_heads)
        self.attention_dropout = nn.Dropout(config.dropout)
        self.attention_norm = nn.LayerNorm(config.embed_dim)
        self.feed_forward = FeedForward(config.embed_dim, config.dropout)
        self.ffn_norm = nn.LayerNorm(config.embed_dim)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        attention, weights = self.attention(x)
        # Figure 1 と同じ順序で、入力を足してから文字ごとに正規化する。
        x = self.attention_norm(x + self.attention_dropout(attention))
        x = self.ffn_norm(x + self.feed_forward(x))
        return x, weights


class MiniGPT(nn.Module):
    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.config = config
        self.embedding = TokenPositionEmbedding(config.vocab_size, config.block_size, config.embed_dim)
        self.blocks = nn.ModuleList(TransformerBlock(config) for _ in range(config.num_layers))
        self.language_head = nn.Linear(config.embed_dim, config.vocab_size)

    def forward(
        self, token_ids: torch.Tensor, *, return_attention: bool = False
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        x = self.embedding(token_ids)
        attention_by_layer = []
        for block in self.blocks:
            x, weights = block(x)
            if return_attention:
                attention_by_layer.append(weights)

        # 各位置から、次に来る文字の語彙サイズ分の得点を作る。
        return self.language_head(x), attention_by_layer

import torch
from torch import nn


class TokenPositionEmbedding(nn.Module):
    """文字IDと位置番号をベクトルに変えて足し合わせる。"""

    def __init__(self, vocab_size: int, max_seq_len: int, embed_dim: int) -> None:
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, embed_dim)
        self.position_embedding = nn.Embedding(max_seq_len, embed_dim)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        # 入力の形状は (バッチ内の文章数, 1つの文章の文字数)。
        _, seq_len = token_ids.shape
        if seq_len > self.position_embedding.num_embeddings:
            raise ValueError("入力の文字数が位置埋め込みの上限を超えています。")

        positions = torch.arange(seq_len, device=token_ids.device)
        token_vectors = self.token_embedding(token_ids)
        position_vectors = self.position_embedding(positions)

        # (文字数, 埋め込み次元) の位置ベクトルをバッチ内の各文章に足す。
        return token_vectors + position_vectors

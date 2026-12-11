import math

import torch
from torch import nn


class SelfAttentionHead(nn.Module):
    """1ヘッド分の因果Self-Attentionで、出力と参照の重みを返す。"""

    def __init__(self, embed_dim: int, head_dim: int) -> None:
        super().__init__()
        if head_dim < 1:
            raise ValueError("ヘッドの次元は1以上にしてください。")

        self.query = nn.Linear(embed_dim, head_dim, bias=False)
        self.key = nn.Linear(embed_dim, head_dim, bias=False)
        self.value = nn.Linear(embed_dim, head_dim, bias=False)
        self.scale = math.sqrt(head_dim)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # 同じ入力から、用途ごとに別々のベクトルを作る。
        queries = self.query(x)
        keys = self.key(x)
        values = self.value(x)

        # 行が参照する文字、列が参照される文字。内積をベクトルの次元の平方根で割る。
        scores = (queries @ keys.transpose(-2, -1)) / self.scale

        # 対角線より上は、今の文字より後ろにある位置。
        seq_len = scores.size(-1)
        future = torch.ones((seq_len, seq_len), dtype=torch.bool, device=scores.device)
        future = future.triu(diagonal=1)

        # softmaxに渡す前に未来のスコアを負の無限大にし、重みを0にする。
        scores = scores.masked_fill(future, float("-inf"))

        # 各行の重みを合計1にし、その重みでValueを混ぜ合わせる。
        weights = torch.softmax(scores, dim=-1)
        return weights @ values, weights


class MultiHeadSelfAttention(nn.Module):
    """複数の因果Self-Attentionの出力と、ヘッドごとの重みを返す。"""

    def __init__(self, embed_dim: int, num_heads: int) -> None:
        super().__init__()
        if num_heads < 1 or embed_dim < 1 or embed_dim % num_heads != 0:
            raise ValueError("埋め込み次元を正のヘッド数で割り切れるようにしてください。")

        head_dim = embed_dim // num_heads
        # ModuleListに入れると、各ヘッドのパラメータも学習の対象になる。
        self.heads = nn.ModuleList(
            SelfAttentionHead(embed_dim, head_dim) for _ in range(num_heads)
        )
        self.output_projection = nn.Linear(embed_dim, embed_dim)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        head_outputs = []
        head_weights = []
        for head in self.heads:
            output, weights = head(x)
            head_outputs.append(output)
            head_weights.append(weights)

        # 各文字について、ヘッドの出力をベクトルの方向につないで混ぜ合わせる。
        combined = torch.cat(head_outputs, dim=-1)
        output = self.output_projection(combined)

        # 重みの形状は (文章数, ヘッド数, 参照元の文字数, 参照先の文字数)。
        return output, torch.stack(head_weights, dim=1)

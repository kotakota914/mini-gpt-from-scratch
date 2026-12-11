class CharTokenizer:
    """学習用の文章に含まれる文字と整数IDを相互に変換する。"""

    def __init__(self, text: str) -> None:
        if not text:
            raise ValueError("語彙を作るには1文字以上の文章が必要です。")

        # 重複を取り除いて並べ替え、同じ文字集合なら同じIDになるようにする。
        chars = sorted(set(text))
        self.vocab_size = len(chars)
        self.char_to_id = {char: index for index, char in enumerate(chars)}
        self.id_to_char = {index: char for index, char in enumerate(chars)}

    def encode(self, text: str) -> list[int]:
        """文字列を整数IDのリストにする。語彙にない文字はKeyErrorになる。"""
        return [self.char_to_id[char] for char in text]

    def decode(self, token_ids: list[int]) -> str:
        """整数IDのリストから文字列を復元する。"""
        return "".join(self.id_to_char[token_id] for token_id in token_ids)

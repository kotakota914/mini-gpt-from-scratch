import argparse
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.nn import functional as F

from model import GPTConfig, MiniGPT, get_device
from tokenizer import CharTokenizer


def make_batch(data: torch.Tensor, starts: torch.Tensor, block_size: int, device: torch.device):
    positions = starts[:, None] + torch.arange(block_size)
    # 正解は、入力の各位置から1文字先にずらした列。
    return data[positions].to(device), data[positions + 1].to(device)


def next_char_loss(model: MiniGPT, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    logits, _ = model(x)
    return F.cross_entropy(logits.flatten(0, 1), y.flatten())


@torch.no_grad()
def evaluate(model: MiniGPT, batches: list[tuple[torch.Tensor, torch.Tensor]]) -> list[float]:
    model.eval()
    losses = [next_char_loss(model, x, y).item() for x, y in batches]
    model.train()
    return losses


def save_loss_plot(history: list[tuple[int, float, float]], path: Path) -> None:
    steps, train_losses, val_losses = zip(*history)
    figure, axis = plt.subplots(figsize=(7, 4))
    axis.plot(steps, train_losses, marker="o", label="Train")
    axis.plot(steps, val_losses, marker="o", label="Validation")
    axis.set(xlabel="Training step", ylabel="Cross-entropy loss", title="Next-character prediction")
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description="文字単位のミニGPTを学習する")
    parser.add_argument("--data", type=Path, default=Path(__file__).with_name("input.txt"))
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--out-dir", type=Path, default=Path("runs"))
    args = parser.parse_args()
    if min(args.steps, args.eval_every, args.batch_size) < 1:
        parser.error("steps、eval-every、batch-size は1以上にしてください。")

    torch.manual_seed(42)
    torch.set_num_threads(2)
    device = get_device()
    text = args.data.read_text(encoding="utf-8")
    if not text:
        parser.error("学習データが空です。")
    tokenizer = CharTokenizer(text)
    config = GPTConfig(vocab_size=tokenizer.vocab_size)
    token_ids = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    split_index = int(0.85 * len(token_ids))
    train_data, val_data = token_ids[:split_index], token_ids[split_index:]
    if min(len(train_data), len(val_data)) <= config.block_size:
        parser.error("分割後の学習用・検証用のそれぞれに、25文字以上が必要です。")

    # 学習と検証それぞれで、評価に使う窓の開始位置を最初に固定する。
    eval_batches = []
    for data in (train_data, val_data):
        possible_starts = len(data) - config.block_size
        starts = torch.linspace(0, possible_starts - 1, min(32, possible_starts)).long()
        eval_batches.append(make_batch(data, starts, config.block_size, device))

    model = MiniGPT(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    print(f"デバイス {device} / パラメータ {parameter_count:,} / 学習 {len(train_data)}文字 / 検証 {len(val_data)}文字", flush=True)
    start_time = perf_counter()
    history = [(0, *evaluate(model, eval_batches))]
    print(f"step 0: train {history[0][1]:.3f} / val {history[0][2]:.3f}", flush=True)
    for step in range(1, args.steps + 1):
        starts = torch.randint(len(train_data) - config.block_size, (args.batch_size,))
        x, y = make_batch(train_data, starts, config.block_size, device)
        optimizer.zero_grad(set_to_none=True)
        loss = next_char_loss(model, x, y)
        loss.backward()
        optimizer.step()

        if step % args.eval_every == 0 or step == args.steps:
            train_loss, val_loss = evaluate(model, eval_batches)
            history.append((step, train_loss, val_loss))
            print(f"step {step}: train {train_loss:.3f} / val {val_loss:.3f}", flush=True)

    elapsed = perf_counter() - start_time
    args.out_dir.mkdir(parents=True, exist_ok=True)
    # 文字とIDの対応をモデルと一緒に保存し、生成時に同じ対応を復元する。
    vocab = "".join(tokenizer.id_to_char[index] for index in range(tokenizer.vocab_size))
    torch.save(
        {"config": asdict(config), "state_dict": model.state_dict(), "vocab": vocab},
        args.out_dir / "mini_gpt.pt",
    )
    save_loss_plot(history, args.out_dir / "loss.png")
    print(f"学習 {elapsed:.1f}秒 / 保存先 {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()

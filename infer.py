import argparse
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from model import GPTConfig, MiniGPT, get_device
from tokenizer import CharTokenizer


def load_model(path: Path, device: torch.device) -> tuple[MiniGPT, CharTokenizer]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config = GPTConfig(**checkpoint["config"])
    model = MiniGPT(config)
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval(), CharTokenizer(checkpoint["vocab"])


@torch.inference_mode()
def generate(
    model: MiniGPT,
    token_ids: torch.Tensor,
    steps: int,
    temperature: float,
    seed: int,
) -> torch.Tensor:
    # 温度を変えて比較できるよう、毎回同じシードからサンプリングする。
    generator = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        context = token_ids[:, -model.config.block_size:]
        logits, _ = model(context)
        next_logits = logits[:, -1, :].cpu()
        # 最大値を引いてから温度で割り、softmaxで次の1文字の確率を得る。
        next_logits = next_logits - next_logits.amax(dim=-1, keepdim=True)
        safe_temperature = max(temperature, torch.finfo(next_logits.dtype).tiny)
        probabilities = torch.softmax(next_logits / safe_temperature, dim=-1)
        next_id = torch.multinomial(probabilities, 1, generator=generator)
        token_ids = torch.cat((token_ids, next_id.to(token_ids.device)), dim=1)
    return token_ids


@torch.inference_mode()
def save_attention(model: MiniGPT, token_ids: torch.Tensor, layer: int, path: Path) -> None:
    _, attention_by_layer = model(token_ids, return_attention=True)
    # 選んだ層の、1つ目の文章に対する全ヘッドの重みを取り出す。
    weights = attention_by_layer[layer][0].cpu()
    count, length, _ = weights.shape
    columns = min(count, 2)
    rows = math.ceil(count / columns)
    figure, axes = plt.subplots(
        rows, columns, figsize=(5 * columns, 4 * rows), squeeze=False, layout="constrained"
    )
    ticks = range(length)
    labels = range(1, length + 1)
    for index, axis in enumerate(axes.flat):
        if index >= count:
            axis.set_visible(False)
            continue
        heatmap = axis.imshow(weights[index], vmin=0, vmax=1, cmap="viridis")
        axis.set(title=f"Head {index + 1}", xlabel="Key position", ylabel="Query position")
        axis.set_xticks(ticks, labels)
        axis.set_yticks(ticks, labels)
    figure.colorbar(heatmap, ax=list(axes.flat), label="Attention weight")
    figure.suptitle(f"Causal self-attention / Layer {layer + 1}")
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description="ミニGPTの文章生成とAttentionの可視化")
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/mini_gpt.pt"))
    parser.add_argument("--prompt", default="朝になると、")
    commands = parser.add_subparsers(dest="command", required=True)
    generate_parser = commands.add_parser("generate", help="複数の温度で文章を生成する")
    generate_parser.add_argument("--temperatures", type=float, nargs="+", default=[0.5, 1.0, 1.5])
    generate_parser.add_argument("--new-tokens", type=int, default=60)
    generate_parser.add_argument("--seed", type=int, default=42)
    attention_parser = commands.add_parser("attention", help="Attentionの重みをPNGに保存する")
    attention_parser.add_argument("--layer", type=int, default=1, help="1から始まる層番号")
    attention_parser.add_argument("--output", type=Path, default=Path("runs/attention.png"))
    args = parser.parse_args()

    if not args.prompt:
        parser.error("入力は1文字以上にしてください。")
    if not args.checkpoint.is_file():
        parser.error(f"{args.checkpoint} が見つかりません。先に train.py を実行してください。")
    torch.set_num_threads(2)
    device = get_device()
    model, tokenizer = load_model(args.checkpoint, device)
    try:
        prompt_ids = tokenizer.encode(args.prompt)
    except KeyError as error:
        parser.error(f"語彙にない文字です {error.args[0]!r}")
    token_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    if args.command == "generate":
        if args.new_tokens < 1:
            parser.error("new-tokens は1以上にしてください。")
        if any(not math.isfinite(value) or value <= 0 for value in args.temperatures):
            parser.error("temperature は有限の正の数にしてください。")
        print(f"デバイス {device} / シード {args.seed}")
        for temperature in args.temperatures:
            result = generate(model, token_ids, args.new_tokens, temperature, args.seed)
            print(f"temperature {temperature:g}")
            print(tokenizer.decode(result[0].tolist()))
    else:
        if not 1 <= args.layer <= len(model.blocks):
            parser.error(f"layer は1から{len(model.blocks)}まで指定できます。")
        if len(prompt_ids) > model.config.block_size:
            parser.error(f"可視化する入力は{model.config.block_size}文字までです。")
        save_attention(model, token_ids, args.layer - 1, args.output)
        print(f"デバイス {device} / 保存先 {args.output}")
        print("位置と文字 " + "  ".join(f"{index}={char!r}" for index, char in enumerate(args.prompt, 1)))


if __name__ == "__main__":
    main()

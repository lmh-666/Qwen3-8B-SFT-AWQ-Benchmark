import re
from pathlib import Path

import matplotlib.pyplot as plt

OUTPUT = Path("result/formal/figures")
OUTPUT.mkdir(parents=True, exist_ok=True)

models = {
    "Merged BF16": "merged",
    "AWQ-INT4": "awq",
}

concurrencies = [1, 2, 4, 8, 16]

patterns = {
    "throughput": (
        r"Output token throughput \(tok/s\):\s+([\d.]+)"
    ),
    "ttft": r"Mean TTFT \(ms\):\s+([\d.]+)",
    "tpot": r"Mean TPOT \(ms\):\s+([\d.]+)",
}

benchmark = {}

for display_name, directory in models.items():
    benchmark[display_name] = {
        key: []
        for key in patterns
    }

    for concurrency in concurrencies:
        path = Path(
            f"result/formal/{directory}/logs/c{concurrency}.log"
        )

        text = path.read_text(
            encoding="utf-8",
            errors="ignore",
        )

        for metric, pattern in patterns.items():
            match = re.search(pattern, text)

            if not match:
                raise RuntimeError(
                    f"无法从 {path} 提取 {metric}"
                )

            benchmark[display_name][metric].append(
                float(match.group(1))
            )


def draw_line(metric, ylabel, title, filename):
    plt.figure(figsize=(8, 5))

    for model, values in benchmark.items():
        plt.plot(
            concurrencies,
            values[metric],
            marker="o",
            linewidth=2,
            label=model,
        )

    plt.xlabel("Concurrency")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.xticks(concurrencies)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        OUTPUT / filename,
        dpi=180,
        bbox_inches="tight",
    )
    plt.close()


draw_line(
    "throughput",
    "Output tokens/s",
    "Qwen3-8B Serving Throughput",
    "throughput.png",
)

draw_line(
    "ttft",
    "Mean TTFT (ms)",
    "Qwen3-8B Time to First Token",
    "ttft.png",
)

draw_line(
    "tpot",
    "Mean TPOT (ms)",
    "Qwen3-8B Time per Output Token",
    "tpot.png",
)

quality_logs = {
    "Base": Path("result/formal/eval/base-retry.log"),
    "Merged BF16": Path("result/formal/eval/merged.log"),
    "AWQ-INT4": Path("result/formal/eval/awq.log"),
}

quality = {}

for model, path in quality_logs.items():
    text = path.read_text(
        encoding="utf-8",
        errors="ignore",
    )

    ceval_match = re.search(
        r"\|ceval-valid\|.*?\|acc\s+\|.*?\|\s*([\d.]+)\|",
        text,
    )
    ppl_match = re.search(
        r"\|.*?\|.*?\|word_perplexity\s*\|.*?\|\s*([\d.]+)\|",
        text,
    )

    if not ceval_match or not ppl_match:
        raise RuntimeError(
            f"无法从 {path} 提取质量指标"
        )

    quality[model] = {
        "ceval": float(ceval_match.group(1)),
        "ppl": float(ppl_match.group(1)),
    }

names = list(quality)
ceval_values = [
    quality[name]["ceval"] * 100
    for name in names
]

plt.figure(figsize=(8, 5))
bars = plt.bar(
    names,
    ceval_values,
    color=["#64748b", "#2563eb", "#f97316"],
)

plt.ylabel("CEval Accuracy (%)")
plt.title("Formal Model Quality Comparison")
plt.ylim(
    max(0, min(ceval_values) - 5),
    min(100, max(ceval_values) + 5),
)
plt.grid(axis="y", alpha=0.3)

for bar, value in zip(bars, ceval_values):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        value + 0.25,
        f"{value:.2f}%",
        ha="center",
    )

plt.tight_layout()
plt.savefig(
    OUTPUT / "ceval.png",
    dpi=180,
    bbox_inches="tight",
)
plt.close()

print("图表生成完成：")
for path in sorted(OUTPUT.glob("*.png")):
    print(path)

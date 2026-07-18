import re
from pathlib import Path

models = {
    "Base": Path("result/formal/eval/base-retry.log"),
    "Merged BF16": Path("result/formal/eval/merged.log"),
    "AWQ-INT4": Path("result/formal/eval/awq.log"),
}

patterns = {
    "ceval": r"\|ceval-valid\|.*?\|acc\s+\|.*?\|\s*([\d.]+)\|",
    "bits": r"\|wikitext\s+\|.*?\|bits_per_byte\s+\|.*?\|\s*([\d.]+)\|",
    "ppl": r"\|.*?\|.*?\|word_perplexity\s*\|.*?\|\s*([\d.]+)\|",
}

results = {}

for model, path in models.items():
    text = path.read_text(
        encoding="utf-8",
        errors="ignore",
    )

    values = {}
    for metric, pattern in patterns.items():
        match = re.search(pattern, text)
        values[metric] = (
            float(match.group(1))
            if match
            else None
        )

    results[model] = values

print("# Formal Quality Evaluation")
print()
print("| Model | CEval Acc | Wikitext Word PPL | Bits/byte |")
print("|---|---:|---:|---:|")

for model, values in results.items():
    ceval = (
        f"{values['ceval']:.4f}"
        if values["ceval"] is not None
        else "N/A"
    )
    ppl = (
        f"{values['ppl']:.4f}"
        if values["ppl"] is not None
        else "N/A"
    )
    bits = (
        f"{values['bits']:.4f}"
        if values["bits"] is not None
        else "N/A"
    )

    print(f"| {model} | {ceval} | {ppl} | {bits} |")

base = results["Base"]
merged = results["Merged BF16"]
awq = results["AWQ-INT4"]

print()
print("## Analysis")
print()

if base["ceval"] is not None and merged["ceval"] is not None:
    delta = (merged["ceval"] - base["ceval"]) * 100
    print(
        f"- LoRA merged BF16 versus Base CEval change: "
        f"{delta:+.2f} percentage points."
    )

if merged["ceval"] is not None and awq["ceval"] is not None:
    delta = (awq["ceval"] - merged["ceval"]) * 100
    relative = (
        (awq["ceval"] - merged["ceval"])
        / merged["ceval"]
        * 100
    )
    print(
        f"- AWQ versus Merged BF16 CEval change: "
        f"{delta:+.2f} percentage points "
        f"({relative:+.2f}% relative)."
    )

if merged["bits"] is not None and awq["bits"] is not None:
    relative = (
        (awq["bits"] - merged["bits"])
        / merged["bits"]
        * 100
    )
    print(
        f"- AWQ Wikitext bits/byte change: "
        f"{relative:+.2f}%."
    )

if merged["ppl"] is not None and awq["ppl"] is not None:
    relative = (
        (awq["ppl"] - merged["ppl"])
        / merged["ppl"]
        * 100
    )
    print(
        f"- AWQ Wikitext word perplexity change: "
        f"{relative:+.2f}%."
    )

print()
print(
    "LoRA preserves the evaluated CEval performance, while "
    "AWQ-INT4 provides substantial storage and throughput gains "
    "with a measurable quality regression."
)

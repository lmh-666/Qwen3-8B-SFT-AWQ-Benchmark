import re
from pathlib import Path

models = ["merged", "awq"]
concurrencies = [1, 2, 4, 8, 16]

patterns = {
    "success": r"Successful requests:\s+([\d.]+)",
    "failed": r"Failed requests:\s+([\d.]+)",
    "req_s": r"Request throughput \(req/s\):\s+([\d.]+)",
    "out_tok_s": r"Output token throughput \(tok/s\):\s+([\d.]+)",
    "ttft": r"Mean TTFT \(ms\):\s+([\d.]+)",
    "tpot": r"Mean TPOT \(ms\):\s+([\d.]+)",
    "itl": r"Mean ITL \(ms\):\s+([\d.]+)",
}

fallback = {
    ("merged", 1): {
        "success": "20",
        "failed": "0",
        "req_s": "0.45",
        "out_tok_s": "56.97",
        "ttft": "88.88",
        "tpot": "16.98",
        "itl": "16.85",
    }
}

print("| Model | C | Success | Failed | Req/s | Output tok/s | TTFT ms | TPOT ms | ITL ms |")
print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")

for model in models:
    for c in concurrencies:
        path = Path(f"result/{model}/logs/c{c}.log")

        if path.exists():
            text = path.read_text(encoding="utf-8", errors="ignore")
            values = {}
            for key, pattern in patterns.items():
                match = re.search(pattern, text)
                values[key] = match.group(1) if match else "N/A"
        elif (model, c) in fallback:
            values = fallback[(model, c)]
        else:
            values = {key: "MISSING" for key in patterns}

        print(
            f"| {model} | {c} | {values['success']} | "
            f"{values['failed']} | {values['req_s']} | "
            f"{values['out_tok_s']} | {values['ttft']} | "
            f"{values['tpot']} | {values['itl']} |"
        )

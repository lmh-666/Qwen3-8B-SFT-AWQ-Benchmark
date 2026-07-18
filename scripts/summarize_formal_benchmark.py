import re
from pathlib import Path

models = {
    "merged": "Formal Merged BF16",
    "awq": "Formal AWQ-INT4",
}

concurrencies = [1, 2, 4, 8, 16]

patterns = {
    "success": r"Successful requests:\s+([\d.]+)",
    "failed": r"Failed requests:\s+([\d.]+)",
    "req_s": r"Request throughput \(req/s\):\s+([\d.]+)",
    "tok_s": r"Output token throughput \(tok/s\):\s+([\d.]+)",
    "ttft": r"Mean TTFT \(ms\):\s+([\d.]+)",
    "tpot": r"Mean TPOT \(ms\):\s+([\d.]+)",
    "itl": r"Mean ITL \(ms\):\s+([\d.]+)",
}

print("# Formal Serving Benchmark")
print()
print("| Model | C | Success | Failed | Req/s | Output tok/s | TTFT ms | TPOT ms | ITL ms |")
print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")

for model, display_name in models.items():
    for concurrency in concurrencies:
        path = Path(
            f"result/formal/{model}/logs/c{concurrency}.log"
        )

        if not path.exists():
            values = {
                key: "MISSING"
                for key in patterns
            }
        else:
            text = path.read_text(
                encoding="utf-8",
                errors="ignore",
            )
            values = {}

            for key, pattern in patterns.items():
                match = re.search(pattern, text)
                values[key] = (
                    match.group(1)
                    if match
                    else "N/A"
                )

        print(
            f"| {display_name} | {concurrency} | "
            f"{values['success']} | {values['failed']} | "
            f"{values['req_s']} | {values['tok_s']} | "
            f"{values['ttft']} | {values['tpot']} | "
            f"{values['itl']} |"
        )

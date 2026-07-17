import json
import random
import re
from pathlib import Path

from modelscope.msdatasets import MsDataset

SEED = 42
TRAIN_SIZE = 1000
VALIDATION_SIZE = 100
CALIBRATION_SIZE = 128

MIN_PROMPT_LENGTH = 5
MAX_PROMPT_LENGTH = 2000
MIN_ANSWER_LENGTH = 20
MAX_ANSWER_LENGTH = 6000

OUTPUT_DIR = Path("data/processed")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SMOKE_PATH = OUTPUT_DIR / "smoke.jsonl"
TRAIN_PATH = OUTPUT_DIR / "formal_train_1000.jsonl"
VALIDATION_PATH = OUTPUT_DIR / "formal_validation_100.jsonl"
CALIBRATION_PATH = OUTPUT_DIR / "formal_awq_calibration_128.jsonl"
METADATA_PATH = OUTPUT_DIR / "formal_metadata.json"


def normalize_text(value):
    text = str(value or "").strip()
    text = re.sub(r"\r\n?", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text


def normalized_prompt_key(text):
    return re.sub(r"\s+", "", text).lower()


def valid_pair(prompt, answer):
    return (
        MIN_PROMPT_LENGTH <= len(prompt) <= MAX_PROMPT_LENGTH
        and MIN_ANSWER_LENGTH <= len(answer) <= MAX_ANSWER_LENGTH
    )


def build_row(prompt, answer):
    return {
        "messages": [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": answer},
        ]
    }


def save_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


print("=" * 60)
print("加载AI-ModelScope/alpaca-gpt4-data-zh")
print("=" * 60)

dataset = MsDataset.load(
    "alpaca-gpt4-data-zh",
    namespace="AI-ModelScope",
    split="train",
)

public_rows = []
seen_public = set()
invalid_count = 0
duplicate_count = 0

for item in dataset:
    instruction = normalize_text(item.get("instruction", ""))
    extra_input = normalize_text(item.get("input", ""))
    answer = normalize_text(item.get("output", ""))

    prompt = instruction
    if extra_input:
        prompt = instruction + "\n\n" + extra_input

    if not valid_pair(prompt, answer):
        invalid_count += 1
        continue

    key = normalized_prompt_key(prompt)

    if key in seen_public:
        duplicate_count += 1
        continue

    seen_public.add(key)
    public_rows.append(build_row(prompt, answer))

print("公开数据有效数量：", len(public_rows))
print("长度过滤数量：", invalid_count)
print("重复过滤数量：", duplicate_count)

required_public_rows = TRAIN_SIZE + VALIDATION_SIZE

if len(public_rows) < required_public_rows:
    raise RuntimeError(
        f"有效公开数据只有 {len(public_rows)} 条，"
        f"至少需要 {required_public_rows} 条"
    )

random.Random(SEED).shuffle(public_rows)

# 先独立划分验证集，避免后面进入训练集。
validation_rows = public_rows[:VALIDATION_SIZE]
remaining_public_rows = public_rows[VALIDATION_SIZE:]

validation_keys = {
    normalized_prompt_key(row["messages"][0]["content"])
    for row in validation_rows
}

# 如果此前保留了10条AI Infra smoke数据，则加入正式训练集。
infra_rows = []
infra_keys = set()

if SMOKE_PATH.exists():
    print("发现专项数据：", SMOKE_PATH)

    with SMOKE_PATH.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, 1):
            try:
                item = json.loads(line)
                messages = item["messages"]

                user_message = next(
                    message
                    for message in messages
                    if message.get("role") == "user"
                )
                assistant_message = next(
                    message
                    for message in messages
                    if message.get("role") == "assistant"
                )

                prompt = normalize_text(user_message.get("content", ""))
                answer = normalize_text(
                    assistant_message.get("content", "")
                )

                if not valid_pair(prompt, answer):
                    print(
                        f"跳过专项数据第 {line_number} 行："
                        "长度不合格"
                    )
                    continue

                key = normalized_prompt_key(prompt)

                if key in validation_keys or key in infra_keys:
                    continue

                infra_keys.add(key)
                infra_rows.append(build_row(prompt, answer))

            except Exception as error:
                print(
                    f"跳过专项数据第 {line_number} 行：{error}"
                )
else:
    print("未发现smoke.jsonl，将全部使用公开数据")

if len(infra_rows) > TRAIN_SIZE:
    infra_rows = infra_rows[:TRAIN_SIZE]

public_train_size = TRAIN_SIZE - len(infra_rows)

train_rows = (
    remaining_public_rows[:public_train_size]
    + infra_rows
)

random.Random(SEED).shuffle(train_rows)

if len(train_rows) != TRAIN_SIZE:
    raise RuntimeError(
        f"训练集数量错误：期望 {TRAIN_SIZE}，"
        f"实际 {len(train_rows)}"
    )

if len(validation_rows) != VALIDATION_SIZE:
    raise RuntimeError(
        f"验证集数量错误：期望 {VALIDATION_SIZE}，"
        f"实际 {len(validation_rows)}"
    )

train_keys = {
    normalized_prompt_key(row["messages"][0]["content"])
    for row in train_rows
}

validation_keys = {
    normalized_prompt_key(row["messages"][0]["content"])
    for row in validation_rows
}

overlap = train_keys & validation_keys

if overlap:
    raise RuntimeError(
        f"训练集和验证集存在 {len(overlap)} 条重复问题"
    )

calibration_rows = random.Random(SEED).sample(
    train_rows,
    CALIBRATION_SIZE,
)

save_jsonl(TRAIN_PATH, train_rows)
save_jsonl(VALIDATION_PATH, validation_rows)
save_jsonl(CALIBRATION_PATH, calibration_rows)

metadata = {
    "source": "AI-ModelScope/alpaca-gpt4-data-zh",
    "source_license": "CC BY-NC 4.0",
    "random_seed": SEED,
    "public_rows_after_cleaning": len(public_rows),
    "invalid_rows_removed": invalid_count,
    "duplicate_rows_removed": duplicate_count,
    "infra_rows_added": len(infra_rows),
    "train_rows": len(train_rows),
    "validation_rows": len(validation_rows),
    "awq_calibration_rows": len(calibration_rows),
    "train_validation_overlap": len(overlap),
    "train_path": str(TRAIN_PATH),
    "validation_path": str(VALIDATION_PATH),
    "calibration_path": str(CALIBRATION_PATH),
}

METADATA_PATH.write_text(
    json.dumps(metadata, ensure_ascii=False, indent=2),
    encoding="utf-8",
)

print()
print("=" * 60)
print("数据准备成功")
print("=" * 60)
print("训练集：", TRAIN_PATH, len(train_rows))
print("验证集：", VALIDATION_PATH, len(validation_rows))
print("AWQ校准集：", CALIBRATION_PATH, len(calibration_rows))
print("AI Infra专项数据：", len(infra_rows))
print("训练/验证重叠：", len(overlap))

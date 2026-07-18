import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from llmcompressor import oneshot
from llmcompressor.modifiers.awq import AWQModifier

MODEL = "quantize/formal-merged"
OUTPUT = "quantize/formal-awq-int4"
DATA = "data/processed/formal_awq_calibration_128.jsonl"

print("加载 tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(
    MODEL,
    trust_remote_code=True,
)

print("加载 merged 模型...")
model = AutoModelForCausalLM.from_pretrained(
    MODEL,
    dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True,
)

print("加载校准数据...")
dataset = load_dataset(
    "json",
    data_files=DATA,
    split="train",
)

dataset = dataset.shuffle(seed=42)
dataset = dataset.select(range(min(128, len(dataset))))

def preprocess(sample):
    text = tokenizer.apply_chat_template(
        sample["messages"],
        tokenize=False,
        add_generation_prompt=False,
    )
    return {"text": text}

dataset = dataset.map(preprocess)

print("校准样本数：", len(dataset))
print("第一条校准文本：")
print(dataset[0]["text"][:500])

recipe = AWQModifier(
    targets="Linear",
    scheme="W4A16",
    ignore=["lm_head"],
)

print("开始 AWQ W4A16 量化...")

oneshot(
    model=model,
    tokenizer=tokenizer,
    dataset=dataset,
    recipe=recipe,
    max_seq_length=512,
    num_calibration_samples=len(dataset),
    output_dir=OUTPUT,
)

tokenizer.save_pretrained(OUTPUT)

print("AWQ量化完成：", OUTPUT)

import os, gc, json, shutil, torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer
from peft import LoraConfig, get_peft_model
from llmcompressor import oneshot
from llmcompressor.modifiers.awq import AWQModifier

BASE_MODEL = "/root/autodl-tmp/Qwen3-8B"
DATA_PATH = "/root/autodl-tmp/Qwen3-8B-SFT-AWQ-Benchmark/1_sft_lora/sft_reflection_dataset.jsonl"
LORA_OUT = "/root/autodl-tmp/Qwen3-8B-SFT-AWQ-Benchmark/1_sft_lora/lora_adapter"
MERGED_OUT = "/root/autodl-tmp/Qwen3-8B-SFT-merged"
AWQ_OUT = "/root/autodl-tmp/Qwen3-8B-SFT-AWQ"
MAX_LEN = 3072

def row_to_messages(row):
    msgs = []
    if row.get("system"):
        msgs.append({"role": "system", "content": row["system"]})
    for turn in row["conversations"]:
        frm = turn["from"]
        val = turn["value"]
        if frm == "human":
            msgs.append({"role": "user", "content": val})
        elif frm == "gpt":
            calls = json.loads(val) if isinstance(val, str) else val
            formatted_calls = []
            for idx, c in enumerate(calls):
                args = c.get("arguments", {})
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except Exception:
                        pass
                formatted_calls.append({
                    "id": f"call_{idx}",
                    "type": "function",
                    "function": {"name": c["name"], "arguments": args},
                })
            msgs.append({"role": "assistant", "content": "", "tool_calls": formatted_calls})
        elif frm == "observation":
            msgs.append({"role": "tool", "content": val if isinstance(val, str) else json.dumps(val, ensure_ascii=False)})
    return msgs

def render_chat(tokenizer, msgs, tools, add_gen=False):
    if isinstance(tools, str):
        tools = json.loads(tools)
    if isinstance(tools, list):
        tools = [t if ("type" in t and "function" in t) else {"type": "function", "function": t} for t in tools]
    kwargs = dict(tools=tools, tokenize=False, add_generation_prompt=add_gen)
    try:
        return tokenizer.apply_chat_template(msgs, enable_thinking=False, **kwargs)
    except TypeError:
        return tokenizer.apply_chat_template(msgs, **kwargs)

class MaskedToolSFTDataset(Dataset):
    def __init__(self, rows, tokenizer):
        self.samples = []
        for row in rows:
            tools = row.get("tools") or None
            msgs = row_to_messages(row)
            full_text = render_chat(tokenizer, msgs, tools, add_gen=False)
            full_ids = tokenizer(full_text, truncation=True, max_length=MAX_LEN, add_special_tokens=False)["input_ids"]
            labels = [-100] * len(full_ids)

            for i, m in enumerate(msgs):
                if m["role"] == "assistant":
                    prefix_text = render_chat(tokenizer, msgs[:i], tools, add_gen=True)
                    upto_text = render_chat(tokenizer, msgs[:i+1], tools, add_gen=False)
                    start = len(tokenizer(prefix_text, add_special_tokens=False)["input_ids"])
                    end = min(len(tokenizer(upto_text, add_special_tokens=False)["input_ids"]), len(full_ids))
                    for pos in range(start, end):
                        labels[pos] = full_ids[pos]

            self.samples.append({
                "input_ids": torch.tensor(full_ids, dtype=torch.long),
                "attention_mask": torch.ones(len(full_ids), dtype=torch.long),
                "labels": torch.tensor(labels, dtype=torch.long),
            })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]

def collate_pad(batch, pad_id):
    max_l = max(x["input_ids"].size(0) for x in batch)
    input_ids, attn_mask, labels = [], [], []
    for x in batch:
        pad_len = max_l - x["input_ids"].size(0)
        input_ids.append(torch.cat([x["input_ids"], torch.full((pad_len,), pad_id, dtype=torch.long)]))
        attn_mask.append(torch.cat([x["attention_mask"], torch.zeros(pad_len, dtype=torch.long)]))
        labels.append(torch.cat([x["labels"], torch.full((pad_len,), -100, dtype=torch.long)]))
    return {"input_ids": torch.stack(input_ids), "attention_mask": torch.stack(attn_mask), "labels": torch.stack(labels)}

def main():
    print(">>> [1/3] 加载分词器与 26 条反思轨迹数据集...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    rows = [json.loads(line) for line in open(DATA_PATH, "r", encoding="utf-8") if line.strip()]
    dataset = MaskedToolSFTDataset(rows, tokenizer)
    sup_tokens = sum((x["labels"] != -100).sum().item() for x in dataset)
    print(f"数据集构建完成：共 {len(dataset)} 条多轮轨迹，有效监督 Assistant Token 数 = {sup_tokens}")
    assert sup_tokens > 0, "Assistant监督Token掩码异常！"

    print(">>> [2/3] 启动 LoRA 监督微调 (BF16 + Gradient Checkpointing)...")
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.bfloat16, device_map="auto", trust_remote_code=True)
    model.enable_input_require_grads()
    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    args = TrainingArguments(
        output_dir=LORA_OUT,
        num_train_epochs=8,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_steps=5,
        bf16=True,
        gradient_checkpointing=True,
        logging_steps=4,
        save_strategy="no",
        report_to="none",
        remove_unused_columns=False,
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=dataset,
        data_collator=lambda b: collate_pad(b, tokenizer.pad_token_id),
    )
    trainer.train()

    print(">>> 融合 LoRA 权重至临时目录...")
    merged_model = model.merge_and_unload()
    if os.path.exists(MERGED_OUT):
        shutil.rmtree(MERGED_OUT)
    merged_model.save_pretrained(MERGED_OUT, safe_serialization=True)
    tokenizer.save_pretrained(MERGED_OUT)

    del model, merged_model, trainer
    gc.collect()
    torch.cuda.empty_cache()

    print(">>> [3/3] 执行 AWQ 4-bit (W4A16) 校准量化导出...")
    from datasets import Dataset as HFDataset
    calib_texts = [render_chat(tokenizer, row_to_messages(r), r.get("tools") or None, add_gen=False) for r in rows]
    calib_ds = HFDataset.from_dict({"text": calib_texts})

    recipe = [AWQModifier(targets="Linear", scheme="W4A16", ignore=["lm_head"])]
    oneshot(
        model=MERGED_OUT,
        dataset=calib_ds,
        recipe=recipe,
        max_seq_length=MAX_LEN,
        num_calibration_samples=len(calib_ds),
        output_dir=AWQ_OUT,
    )
    tokenizer.save_pretrained(AWQ_OUT)

    # 清理临时合并权重，释放 16GB 数据盘空间
    shutil.rmtree(MERGED_OUT, ignore_errors=True)
    print(f">>> P2 全流程完成！微调+量化模型已保存至: {AWQ_OUT}")

if __name__ == "__main__":
    main()

"""
Instruction LoRA fine-tune using bundled JSONL or databricks-dolly-15k samples.
Run on GPU/Colab for practical runtimes.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SAMPLES_PATH = Path(__file__).resolve().parent / "sample_data" / "instruction_samples.jsonl"


@dataclass
class TrainConfig:
    base_model: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    output_dir: str = "./lora-tinyllama-demo"
    max_length: int = 512
    lr: float = 2e-4
    epochs: int = 1
    batch: int = 1
    grad_accum: int = 8


def load_instruction_jsonl(path: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        instr = str(obj.get("instruction", "")).strip()
        resp = str(obj.get("response", "")).strip()
        if instr and resp:
            rows.append({"instruction": instr, "response": resp})
    return rows


def build_instruction_dataset(jsonl_path: Path, use_dolly: bool, dolly_limit: int) -> Dataset:
    rows = load_instruction_jsonl(jsonl_path)
    if use_dolly:
        try:
            from shared.live_data import fetch_dolly_instruction_samples

            rows.extend(fetch_dolly_instruction_samples(limit=dolly_limit))
        except Exception as exc:
            print(f"Dolly fetch skipped: {exc}")
    if not rows:
        rows = [
            {
                "instruction": "What is RAG?",
                "response": "Retrieval-Augmented Generation combines a retriever with an LLM.",
            },
        ]
    formatted = [
        {
            "text": f"### Instruction:\n{r['instruction']}\n\n### Response:\n{r['response']}\n"
        }
        for r in rows
    ]
    print(f"Training on {len(formatted)} instruction rows.")
    return Dataset.from_list(formatted)


def tokenize_rows(ds: Dataset, tokenizer, max_length: int):
    def _tok(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=max_length,
            padding="max_length",
        )

    return ds.map(_tok, batched=True, remove_columns=["text"])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--out", type=str, default="./lora-tinyllama-demo")
    p.add_argument("--jsonl", type=str, default=str(SAMPLES_PATH))
    p.add_argument("--use-dolly", action="store_true", help="Augment with HF dolly-15k samples")
    p.add_argument("--dolly-limit", type=int, default=150)
    args = p.parse_args()

    cfg = TrainConfig(output_dir=args.out, epochs=args.epochs)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(cfg.base_model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        cfg.base_model,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        device_map="auto" if device == "cuda" else None,
    )
    if device == "cpu":
        model = model.to("cpu")

    lora = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    raw = build_instruction_dataset(Path(args.jsonl), args.use_dolly, args.dolly_limit)
    tok_ds = tokenize_rows(raw, tokenizer, cfg.max_length)

    collator = DataCollatorForLanguageModeling(tokenizer, mlm=False)

    targs = TrainingArguments(
        output_dir=cfg.output_dir,
        learning_rate=cfg.lr,
        num_train_epochs=cfg.epochs,
        per_device_train_batch_size=cfg.batch,
        gradient_accumulation_steps=cfg.grad_accum,
        logging_steps=1,
        save_strategy="epoch",
        fp16=device == "cuda",
    )

    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=tok_ds,
        data_collator=collator,
    )
    trainer.train()
    model.save_pretrained(cfg.output_dir)
    tokenizer.save_pretrained(cfg.output_dir)
    print(f"Saved LoRA adapter to {cfg.output_dir}")


if __name__ == "__main__":
    main()

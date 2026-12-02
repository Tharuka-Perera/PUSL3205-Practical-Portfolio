import json
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
                          DataCollatorForLanguageModeling, Trainer, TrainingArguments)

ROOT = Path(__file__).resolve().parent
cfg = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
if cfg["use_4bit"] and not torch.cuda.is_available():
    raise RuntimeError("4-bit QLoRA in this starter requires a supported CUDA environment.")

tokenizer = AutoTokenizer.from_pretrained(cfg["model_name"])
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model_kwargs = {"torch_dtype": torch.float16 if torch.cuda.is_available() else torch.float32}
if cfg["use_4bit"]:
    model_kwargs["quantization_config"] = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
model = AutoModelForCausalLM.from_pretrained(cfg["model_name"], **model_kwargs)
if cfg["use_4bit"]:
    model = prepare_model_for_kbit_training(model)
model.config.use_cache = False

# Enable input gradients for LoRA with gradient checkpointing
if torch.cuda.is_available():
    model.enable_input_require_grads()

lora = LoraConfig(
    r=cfg["lora_rank"], lora_alpha=cfg["lora_alpha"],
    lora_dropout=cfg["lora_dropout"], bias="none", task_type="CAUSAL_LM",
    target_modules="all-linear",
)
model = get_peft_model(model, lora)
model.print_trainable_parameters()

files = {"train": str(ROOT / cfg["train_file"])}
raw = load_dataset("json", data_files=files)["train"]
required = {"question", "answer"}
if not required.issubset(raw.column_names):
    raise ValueError(f"Training JSONL requires fields {sorted(required)}")
if len(raw) < 30:
    raise ValueError(f"Lab sheet requires at least 30 Q&A pairs; found {len(raw)}")

def format_example(row):
    return {"text": f"### Question:\n{row['question'].strip()}\n\n### Answer:\n{row['answer'].strip()}{tokenizer.eos_token}"}

formatted = raw.map(format_example)
def tokenize(batch):
    return tokenizer(batch["text"], truncation=True, max_length=cfg["max_length"])

tokenized = formatted.map(tokenize, batched=True, remove_columns=formatted.column_names)
args = TrainingArguments(
    output_dir=str(ROOT / "outputs/checkpoints"),
    num_train_epochs=cfg["epochs"],
    learning_rate=cfg["learning_rate"],
    per_device_train_batch_size=cfg["batch_size"],
    gradient_accumulation_steps=cfg["gradient_accumulation_steps"],
    logging_steps=1,
    save_strategy="epoch",
    report_to="none",
    fp16=torch.cuda.is_available(),
    gradient_checkpointing=torch.cuda.is_available(),
    gradient_checkpointing_kwargs={"use_reentrant": False},
    seed=cfg["seed"],
)
trainer = Trainer(
    model=model, args=args, train_dataset=tokenized,
    data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
)
result = trainer.train()
out = ROOT / cfg["output_dir"]
out.mkdir(parents=True, exist_ok=True)
model.save_pretrained(out)
tokenizer.save_pretrained(out)
(out / "training_summary.json").write_text(
    json.dumps({"model_name": cfg["model_name"], "train_examples": len(raw),
                "train_loss": result.metrics.get("train_loss"), "config": cfg}, indent=2),
    encoding="utf-8",
)
print(f"Saved adapter and summary to {out}")

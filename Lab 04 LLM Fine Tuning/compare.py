import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent
cfg = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
eval_rows = [json.loads(line) for line in (ROOT / cfg["eval_file"]).read_text(encoding="utf-8").splitlines() if line.strip()]
train_questions = {json.loads(line)["question"].strip().casefold() for line in (ROOT / cfg["train_file"]).read_text(encoding="utf-8").splitlines() if line.strip()}
if any(row["question"].strip().casefold() in train_questions for row in eval_rows):
    raise ValueError("An evaluation prompt appears in training data; keep held-out prompts separate.")

tokenizer = AutoTokenizer.from_pretrained(cfg["model_name"])
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
device = "cuda" if torch.cuda.is_available() else "cpu"
base = AutoModelForCausalLM.from_pretrained(cfg["model_name"], torch_dtype="auto").to(device)
adapted = PeftModel.from_pretrained(
    AutoModelForCausalLM.from_pretrained(cfg["model_name"], torch_dtype="auto").to(device),
    ROOT / cfg["output_dir"],
)

def answer(model, question):
    prompt = f"### Question:\n{question}\n\n### Answer:\n"
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        ids = model.generate(**inputs, max_new_tokens=120, do_sample=False,
                             pad_token_id=tokenizer.eos_token_id)
    return tokenizer.decode(ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()

results = []
for row in eval_rows:
    results.append({"question": row["question"], "reference_answer": row.get("answer", ""),
                    "base_model_answer": answer(base, row["question"]),
                    "fine_tuned_answer": answer(adapted, row["question"])})
out = ROOT / "outputs/comparison.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"Saved paired comparison for {len(results)} held-out prompts to {out}")

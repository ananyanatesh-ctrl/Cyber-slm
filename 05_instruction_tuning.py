"""Step 5: instruction-tune the CPT model (LoRA, loss on the response only), then merge."""
import json, torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import (AutoModelForCausalLM, AutoTokenizer, DataCollatorForSeq2Seq, Trainer, TrainingArguments)
from config import *

tok = AutoTokenizer.from_pretrained(CPT_DIR)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(CPT_DIR, torch_dtype=torch.float32)
model = get_peft_model(model, LoraConfig(r=32, lora_alpha=64, lora_dropout=0.05, task_type="CAUSAL_LM",
                       target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
model.print_trainable_parameters()


def enc(ex):
    p = tok(ex["prompt"], add_special_tokens=False).input_ids
    r = tok(ex["response"] + tok.eos_token, add_special_tokens=False).input_ids
    return {"input_ids": (p + r)[:MAX_LEN], "labels": ([-100] * len(p) + r)[:MAX_LEN], "attention_mask": [1] * min(len(p) + len(r), MAX_LEN)}


ds = load_dataset("json", data_files=f"{INSTR_DIR}/train.jsonl")["train"].map(enc, remove_columns=["task", "prompt", "response"])
bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
args = TrainingArguments(output_dir="runs/sft", per_device_train_batch_size=1, gradient_accumulation_steps=16,
                         learning_rate=2e-4, num_train_epochs=1, warmup_steps=30, lr_scheduler_type="cosine",
                         logging_steps=20, save_strategy="no", bf16=bf16, fp16=not bf16, report_to="none")
Trainer(model=model, args=args, train_dataset=ds,
        data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100)).train()
model = model.merge_and_unload()
model.save_pretrained(FINAL_DIR); tok.save_pretrained(FINAL_DIR)
print("Saved final model ->", FINAL_DIR)

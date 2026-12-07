"""v2 instruction tuning from the CPT model. Resumable: if Colab disconnects, just run the same command again."""
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, DataCollatorForSeq2Seq, Trainer, TrainingArguments
from transformers.trainer_utils import get_last_checkpoint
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


ds = load_dataset("json", data_files=f"{V2_INSTR_DIR}/train.jsonl")["train"].map(enc, remove_columns=["task", "prompt", "response"])
bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
OUT = "runs/sft2"
args = TrainingArguments(output_dir=OUT, per_device_train_batch_size=1, gradient_accumulation_steps=16, learning_rate=2e-4,
                         num_train_epochs=float(os.environ.get("SFT2_EPOCHS", 1)), warmup_steps=30, lr_scheduler_type="cosine",
                         logging_steps=20, save_strategy="steps", save_steps=100, save_total_limit=2,
                         bf16=bf16, fp16=not bf16, report_to="none")
last = get_last_checkpoint(OUT) if os.path.isdir(OUT) else None
print("Resuming from", last) if last else print("Starting fresh")
Trainer(model=model, args=args, train_dataset=ds,
        data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100)).train(resume_from_checkpoint=last)
model = model.merge_and_unload()
model.save_pretrained(V2_DIR); tok.save_pretrained(V2_DIR)
print("Saved v2 model ->", V2_DIR)

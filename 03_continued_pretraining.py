"""Step 3: continued pre-training (CPT) on the cyber corpus: LoRA on all linear layers + trainable embeddings."""
import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import (AutoModelForCausalLM, AutoTokenizer, DataCollatorForLanguageModeling,
                          Trainer, TrainingArguments)
from config import *
from common import load_corpus, is_heldout

tok = AutoTokenizer.from_pretrained(EXT_DIR)
model = AutoModelForCausalLM.from_pretrained(EXT_DIR, torch_dtype=torch.float32)
texts = [r["text"] for r in load_corpus() if not is_heldout(r["text"])]

ids = []
for t in texts:
    ids += tok(t, add_special_tokens=False).input_ids + [tok.eos_token_id]
n = len(ids) // BLOCK
ds = Dataset.from_dict({"input_ids": [ids[i * BLOCK:(i + 1) * BLOCK] for i in range(n)]})
print(f"{len(ids):,} tokens -> {n} blocks of {BLOCK}")

cfg = LoraConfig(r=64, lora_alpha=128, lora_dropout=0.05, task_type="CAUSAL_LM",
                 target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
model = get_peft_model(model, cfg)
inner = model.base_model.model
inner.get_input_embeddings().weight.requires_grad_(True)    # new tokens must actually be learned
inner.get_output_embeddings().weight.requires_grad_(True)
model.print_trainable_parameters()

bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
args = TrainingArguments(output_dir="runs/cpt", per_device_train_batch_size=4, gradient_accumulation_steps=8,
                         learning_rate=1e-4, num_train_epochs=int(os.environ.get("CPT_EPOCHS", 2)),
                         warmup_steps=5, lr_scheduler_type="cosine", logging_steps=20, save_strategy="no",
                         bf16=bf16, fp16=not bf16, report_to="none")
Trainer(model=model, args=args, train_dataset=ds,
        data_collator=DataCollatorForLanguageModeling(tok, mlm=False)).train()

model = model.merge_and_unload()
model.save_pretrained(CPT_DIR); tok.save_pretrained(CPT_DIR)
print("Saved CPT model ->", CPT_DIR)

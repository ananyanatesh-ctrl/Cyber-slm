# CyberLM: a domain-specialised language model for cybersecurity text

Pipeline: **custom tokenizer -> continued pre-training (CPT) -> instruction tuning -> evaluation -> analyst web app**

## Tech stack
| Stage | Tools |
|---|---|
| Base model (open weights) | Qwen2.5-0.5B (swap in 1.5B via `BASE_MODEL`) |
| Data | MITRE ATT&CK (STIX), CISA KEV, NVD CVE API, your own reports in `data/extra/` |
| Tokenizer | HF `tokenizers` / `transformers` (`train_new_from_iterator`, `add_tokens`), mean-of-subwords embedding init |
| CPT + SFT | PyTorch, Transformers `Trainer`, PEFT (LoRA), Accelerate |
| Quantization | bitsandbytes 4-bit NF4 at inference (`QUANT=4bit`) |
| Evaluation | Entity F1, label F1, ROUGE-L, JSON validity, bits-per-char, tokens-per-word |
| Deployment | Gradio |

## Run order (free Colab T4 is enough for the 0.5B model)
```
pip install -r requirements.txt
python 01_collect_data.py          # builds data/raw/corpus.jsonl (needs internet)
python 02_train_tokenizer.py       # -> models/extended + results/tokenizer_report.json
python 03_continued_pretraining.py # -> models/cpt
python 04_build_instruction_data.py
python 05_instruction_tuning.py    # -> models/cyber-lm
python 06_evaluate.py              # -> results/eval_report.json
python app.py
```
Tips: set `CPT_EPOCHS=1` for a quick test; put APT reports / vendor blog text (`.txt`, paragraphs separated by blank lines) in `data/extra/` to enrich the corpus.

## What makes it "explainable"
- Every entity is highlighted in the source text.
- Regex-validated IOCs (CVE, IP, hash, URL, ATT&CK ID) are merged with model output.
- **Hallucination guard:** model entities that do not literally appear in the report are discarded and flagged.

## Be honest in your report/viva (limitations)
- NER labels are *weak supervision* (regex + ATT&CK name gazetteer), not human annotation. Hand-label ~100 test examples for a gold evaluation.
- Summary targets are extractive lead sentences by default. Replace with human or LLM-written summaries for stronger results.
- CPT on a few tens of MB will not rival large models; the claim to make is *relative* gain over the same base model (tokens/word, bits/char, task F1).
- Run ablations: base vs +tokenizer only vs +CPT vs +CPT+SFT. That table is your strongest result.

## Suggested report chapters
1 Introduction & problem | 2 Literature (SecureBERT, CyBERT, domain-adaptive pretraining) | 3 Data & preprocessing | 4 Tokenizer extension | 5 CPT | 6 Instruction tuning | 7 Evaluation & ablations | 8 Web app | 9 Limitations & future work (RAG, human-labelled data, larger base).

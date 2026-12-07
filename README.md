# CyberLM: a domain-adapted language model for cyber threat intelligence

Security teams receive large amounts of unstructured text (threat reports, malware analyses, vulnerability advisories). General language models often misread security jargon or invent details. This project adapts an open-weights language model (Qwen2.5-0.5B) to the cybersecurity domain and wraps it in a web app that **verifies** the model's output before showing it to an analyst.

## What the app does
Paste text, upload a PDF/TXT, or give a URL. The app returns:
- highlighted **entities**: threat actors, malware, tools, CVEs, IPs, hashes, URLs
- **MITRE ATT&CK techniques** mapped from the text, with the matching sentence as evidence
- a **threat brief**, a short summary, and an ATT&CK **kill-chain coverage** table
- **CVE lookup** (CISA Known Exploited Vulnerabilities + NVD records), defanged indicators and lookup links
- **actor / malware / tool profiles** from ATT&CK, and **batch analysis** of several reports with a merged indicator CSV
- exports: ATT&CK Navigator layer, STIX 2.1 bundle, threat brief (.md)

## How it works (NLP pipeline)
1. **Data**: about 1.18 million tokens from MITRE ATT&CK, the CISA KEV list and NVD CVE records.
2. **Tokenizer extension**: a domain BPE was trained and 549 domain words were added as single tokens, with embeddings initialised as the mean of their sub-word embeddings.
3. **Continued pre-training**: next-token (causal LM) training on the security corpus.
4. **Instruction tuning with LoRA**: entity extraction (JSON output), CVE severity and ATT&CK tactic classification, and summarisation.
5. **Hybrid verification layer**: regex extracts indicators; an ATT&CK knowledge base validates names; the model's output is treated as *candidates* and each entity must appear in the text and have a valid type; TF-IDF retrieval maps sentences to techniques.

## Results (v1 model, held-out test sets)
| Task | Metric | Base model | CyberLM |
|---|---|---|---|
| Domain language modelling | bits per character (lower is better) | 1.047 | 0.659 |
| Tokenizer | tokens per word (lower is better) | 1.643 | 1.635 |
| Entity extraction | F1 | 0.305 | 0.966 |
| Severity classification | F1 | 0.247 | 0.517 |
| Summarisation | ROUGE-L | 0.563 | 0.982 |
| Valid JSON output | rate | 56.7 % | 100 % |

Hand-labelled gold set: N = **TO BE FILLED**, entity F1 = **TO BE FILLED**, technique F1 = **TO BE FILLED** (output of `cpu_eval.py`).

## Limitations (please read)
- Entity labels for training and testing are **weak labels** (regex + name lists), so the 0.966 entity F1 measures agreement with those rules, not human-level accuracy.
- Summaries were trained on the first sentences of the text, so the high ROUGE-L reflects copying, not abstraction.
- The tokenizer extension changed tokens per word by only 0.47 %, a negligible effect.
- Evaluation is in-domain, with a small 0.5B model and small test sets.
- The hand-labelled gold set was **drafted with AI assistance and checked by the project author**; it is not independent human annotation.
- A **v2** pipeline (extra data, training script, evaluation harness) is included but **was not trained** because of GPU limits; no v2 results are claimed.

## Running it
The model weights and large data files are **not included** in this repository (GitHub size limits). To run the app you need to rebuild them:
```bash
pip install -r requirements.txt -r requirements_v2.txt pypdf requests
python 01_collect_data.py        # collect data (needs internet)
# run the tokenizer, continued pre-training and instruction-tuning scripts (GPU needed)
python v2_build_data.py          # builds ATT&CK relationship data for profiles
python app.py                    # add SHARE=1 for a temporary public link
```
Without the trained model the app falls back to the untuned base model, or runs in regex + knowledge-base mode (untick "Use language model").

## Files
`app.py`, `analysis.py`, `features.py` (web app and analysis) · `kb.py`, `pipeline.py`, `ioc.py`, `exports.py`, `weaklabel.py` (knowledge base, extraction, exports) · `v2_*.py` (extension, not trained) · `cpu_eval.py` (CPU evaluation) · `data/gold.jsonl`, `results/` (small data and results) · `space_upload.py` (optional Hugging Face Space deployment).

## Course
Natural Language Processing (AI53), Ramaiah Institute of Technology, Department of AI & ML. Supervisor: Dr. A. Ajina.

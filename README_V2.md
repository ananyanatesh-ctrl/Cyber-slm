# CyberLM v2 upgrade pack

Unzip this over your existing project folder (it replaces `app.py` and `config.py`; v1 prompts are unchanged, so the v1 model still works):

```
!unzip -o /content/drive/MyDrive/cyber-slm-v2.zip -d /content/drive/MyDrive/cyber-slm/
%cd /content/drive/MyDrive/cyber-slm
!pip install -q -r requirements_v2.txt
!pip uninstall -y torchao
```

## Suggested one-day order
1. **Start Tier B first (longest job).** `!python v2_build_data.py` (about 5 min, needs internet), then `!python v2_train.py` (about 1 to 1.5 h on a T4).
   It saves checkpoints every 100 steps. If Colab disconnects, mount Drive, `%cd` into the project and run the SAME command again; it resumes.
2. **While it trains (no GPU needed): label your gold set.** Add 30+ lines to `data/gold.jsonl`, each `{"text", "entities": [{"text","type"}], "techniques": [...]}`.
   Label ALL CVE / IP / HASH / URL / ATTACK_ID / MALWARE / TOOL / THREAT_ACTOR mentions. Skip domains. Omit "techniques" if unsure. The 6 starter lines were written by me: verify them.
3. **Tier A demo.** After training ends, `!python app.py` (it prefers `models/cyber-lm-v2`, falls back to `models/cyber-lm`). Tabs: Analyze report (text/PDF/URL), CVE lookup, Ask the knowledge base.
   Exports: ATT&CK Navigator layer (load at mitre-attack.github.io/attack-navigator) and STIX 2.1 bundle. Indicators are shown defanged.
4. **Tier C.** `!python v2_evaluate.py` (about 20 to 30 min). Output: `results/v2_eval_report.json`. Paste it to Claude to write the final results chapter.

## Fallback if v2 training does not finish
Everything except the v2-only model tasks works with your v1 model: technique mapping (retrieval), CVE cards, brief, exports, defanging, and the evaluation (`MODELS=base,v1`). Report v2 as an attempted extension.

## What is honest to claim
- Technique mapping and CVE lookup come from the ATT&CK/KEV knowledge base (retrieval), not from the model. The model is a candidate generator that is verified.
- v2 test data holds out whole threat actors. ner/brief labels are still derived from names, so trust the gold-set numbers more.
- Tune the "Technique match threshold" slider on a few examples; the default 0.20 is uncalibrated.
- Quick demo mode: untick "Use language model" for a fast regex + knowledge-base run.

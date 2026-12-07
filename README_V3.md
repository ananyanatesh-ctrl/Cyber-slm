# CyberLM v3 upgrade (no GPU needed)
Copy these files into your project folder (they replace app.py): app.py, analysis.py, features.py, space_upload.py.
New in the app: kill-chain coverage table, lookup links, downloadable threat brief (.md), batch analysis with merged indicator CSV,
actor / malware / tool profiles from ATT&CK, public link via `SHARE=1 python app.py`.
Needs data/raw/attack_rel.jsonl for profiles (created by v2_build_data.py, which you already ran).

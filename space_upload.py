"""OPTIONAL: publish the app as a permanent Hugging Face Space (free CPU hardware). Run from the project folder:
   HF_TOKEN=hf_xxx SPACE=your-username/cyberlm python space_upload.py        (pip install huggingface_hub first)"""
import os, shutil
from huggingface_hub import HfApi

repo = os.environ["SPACE"]
api = HfApi(token=os.environ["HF_TOKEN"])
api.create_repo(repo, repo_type="space", space_sdk="gradio", exist_ok=True)
stage = "space_stage"
shutil.rmtree(stage, ignore_errors=True)
os.makedirs(f"{stage}/data/raw")
for f in ["app.py", "analysis.py", "features.py", "config.py", "common.py", "ioc.py", "kb.py", "pipeline.py", "weaklabel.py", "exports.py"]:
    shutil.copy(f, stage)
for f in ["corpus.jsonl", "gazetteer.json", "attack_rel.jsonl"]:
    if os.path.exists(f"data/raw/{f}"):
        shutil.copy(f"data/raw/{f}", f"{stage}/data/raw/{f}")
shutil.copytree("models/cyber-lm", f"{stage}/models/cyber-lm")
open(f"{stage}/README.md", "w").write("---\ntitle: CyberLM Analyst\nsdk: gradio\napp_file: app.py\n---\n")
open(f"{stage}/requirements.txt", "w").write("torch\ntransformers\naccelerate\nscikit-learn\npypdf\nrequests\n")
api.upload_folder(folder_path=stage, repo_id=repo, repo_type="space")
print("Done. Your app will be live (after it builds) at https://huggingface.co/spaces/" + repo)

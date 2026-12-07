"""CyberLM Analyst v3.   python app.py        Public link: SHARE=1 python app.py
Env: MODEL_DIR=..., MAX_CHARS=6000, QUANT=4bit"""
import json, os
import torch
import gradio as gr
from config import *
from common import generate, load_model
from analysis import batch_analyze, get_text, run_analysis
from exports import write_exports
from features import Profiles
from kb import KB
from pipeline import segments

MAX_CHARS = int(os.environ.get("MAX_CHARS", 6000))


def pick_model():
    for c in (os.environ.get("MODEL_DIR"), V2_DIR, FINAL_DIR):
        if c and os.path.isdir(c):
            return c
    print(f"[warn] no tuned model found, using untuned {BASE_MODEL}")
    return BASE_MODEL


path = pick_model()
IS_V2 = "v2" in os.path.basename(path.rstrip("/"))
print(f"Loading model: {path} (v2 tasks enabled: {IS_V2})")
tok, model = load_model(path)
kb = KB()
profiles = Profiles(kb)


def analyze_ui(text, url, file, min_score, use_model):
    blank = ([], "", "", [], [], [], "", "", {}, None, None, None)
    try:
        text = get_text(text, url, file, MAX_CHARS)
    except Exception as e:
        return ([], f"Could not read input: {e}") + blank[2:]
    if not text:
        return blank
    r = run_analysis(text, kb, model, tok, IS_V2, min_score, use_model)
    p1, p2 = write_exports(r["techs"], r["ents"], r["summary"])
    p3 = "exports/threat_brief.md"
    open(p3, "w", encoding="utf-8").write(r["brief"] + "\n\n" + r["coverage"] + "\n")
    tech_tbl = [[x["id"], x["name"], ", ".join(x["tactics"]), round(x["score"], 2), x["source"], x["evidence"]] for x in r["techs"]]
    result = {"entities": r["ents"], "techniques": [{"id": x["id"], "name": x["name"], "tactics": x["tactics"], "source": x["source"]} for x in r["techs"]],
              "vulnerabilities": [{"cve": c[0], "cisa_kev": c[1], "severity": c[2]} for c in r["cve_rows"]], "summary": r["summary"]}
    return (segments(text, r["spans"]), r["brief"], r["coverage"], r["ent_tbl"], tech_tbl, r["cve_rows"], r["links"],
            r["summary"], result, p1, p2, p3)


def batch_ui(files, min_score, use_model):
    if not files:
        return [], None
    return batch_analyze(files, kb, model, tok, IS_V2, min_score, use_model, MAX_CHARS)


def cve_lookup(cve_id):
    c = kb.lookup_cve(cve_id or "")
    if not c:
        return "Not in the local knowledge base (it holds the CISA KEV list plus recent NVD records)."
    return (f"**{c['id']}**  \nCISA known-exploited: **{'YES' if c['kev'] else 'no'}**  \n"
            f"Severity (NVD): **{c['severity'] or 'unknown'}**  \n\n{c['text']}")


def ask(question):
    hits = kb.retrieve(question or "", k=3)
    if not hits:
        return "No relevant passage found.", ""
    src = "\n\n".join(f"**{label}**: {txt[:400]}" for label, txt in hits)
    if not IS_V2:
        return "(Answer generation needs the v2 model. Showing retrieved sources only.)", src
    ctx = " ".join(f"[{l}] {t}" for l, t in hits[:2])[:1200]
    return generate(model, tok, build_prompt("qa", ctx, question=question), 120).split("###")[0].strip(), src


EXAMPLE = ("Lazarus Group sent spearphishing emails with a malicious Word attachment. The macro launched PowerShell (T1059.001) to "
           "download a loader from http://cdn-update.example.org/stage2.bin. The attackers then used Mimikatz to dump credentials "
           "from LSASS memory and moved laterally with PsExec. Command-and-control traffic went to 198.51.100.23. The intrusion "
           "abused CVE-2021-44228 for initial access. Payload SHA-256: "
           "3a7bd3e2360a3d29eea436fcfb7e44c735d117c42d1c1835420b6b9942dd4f1b.")

with gr.Blocks(title="CyberLM Analyst v3") as demo:
    gr.Markdown("# CyberLM Analyst v3\nA domain-adapted language model with a verification layer for cyber threat intelligence. "
                "Paste text, upload a PDF or give a URL.")
    with gr.Tab("Analyze report"):
        with gr.Row():
            inp = gr.Textbox(lines=10, label="Report text", value=EXAMPLE, scale=3)
            with gr.Column(scale=1):
                url = gr.Textbox(label="...or a URL")
                up = gr.File(label="...or a PDF/TXT", type="filepath", file_types=[".pdf", ".txt"])
                ms = gr.Slider(0.05, 0.6, value=0.2, step=0.01, label="Technique match threshold")
                um = gr.Checkbox(value=torch.cuda.is_available(), label="Use language model (slower on CPU; off = regex + knowledge base)")
        btn = gr.Button("Analyze", variant="primary")
        hl = gr.HighlightedText(label="Highlighted entities", combine_adjacent=False, show_legend=True)
        brief = gr.Markdown()
        cover = gr.Markdown()
        ent = gr.Dataframe(headers=["Entity", "Type", "Source", "Evidence check", "Defanged"], label="Entities")
        tech = gr.Dataframe(headers=["ID", "Technique", "Tactics", "Score", "Source", "Evidence"], label="ATT&CK techniques")
        cve = gr.Dataframe(headers=["CVE", "CISA KEV", "Severity", "Description"], label="Vulnerabilities")
        links = gr.Markdown()
        summ = gr.Textbox(label="Model summary (extractive)", lines=3)
        js = gr.JSON(label="Structured output")
        with gr.Row():
            f1 = gr.File(label="ATT&CK Navigator layer (.json)")
            f2 = gr.File(label="STIX 2.1 bundle (.json)")
            f3 = gr.File(label="Threat brief (.md)")
        btn.click(analyze_ui, [inp, url, up, ms, um], [hl, brief, cover, ent, tech, cve, links, summ, js, f1, f2, f3])
    with gr.Tab("Batch analysis"):
        gr.Markdown("Upload several reports (PDF or TXT). You get a per-report summary and one merged, de-duplicated indicator list (CSV).")
        bf = gr.File(label="Reports", file_count="multiple", type="filepath", file_types=[".pdf", ".txt"])
        bm = gr.Checkbox(value=False, label="Use language model (much slower for many files)")
        bt = gr.Dataframe(headers=["File", "Entities", "Threat actors", "Malware / tools", "CVEs", "Top techniques", "Characters read"], label="Per-report summary")
        bo = gr.File(label="Merged indicators (.csv)")
        gr.Button("Analyze all", variant="primary").click(batch_ui, [bf, ms, bm], [bt, bo])
    with gr.Tab("Actor / tool profile"):
        gr.Markdown("Look up a threat actor, malware or tool from MITRE ATT&CK (techniques used, tools, evidence).")
        p_in = gr.Textbox(label="Name", placeholder="APT29")
        p_out = gr.Markdown()
        gr.Button("Show profile").click(profiles.profile, p_in, p_out)
    with gr.Tab("CVE lookup"):
        c_in = gr.Textbox(label="CVE ID", placeholder="CVE-2021-44228")
        c_out = gr.Markdown()
        gr.Button("Look up").click(cve_lookup, c_in, c_out)
    with gr.Tab("Ask the knowledge base"):
        q = gr.Textbox(label="Question", placeholder="What action is required for CVE-2021-44228?")
        a = gr.Textbox(label="Answer", lines=3)
        s = gr.Markdown()
        gr.Button("Ask").click(ask, q, [a, s])

if __name__ == "__main__":
    demo.launch(share=os.environ.get("SHARE") == "1")

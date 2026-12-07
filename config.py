import os

BASE_MODEL = os.environ.get("BASE_MODEL", "Qwen/Qwen2.5-0.5B")
RAW_DIR, EXTRA_DIR, INSTR_DIR = "data/raw", "data/extra", "data/instruct"
V2_INSTR_DIR = "data/instruct_v2"
EXT_DIR, CPT_DIR, FINAL_DIR, V2_DIR = "models/extended", "models/cpt", "models/cyber-lm", "models/cyber-lm-v2"
N_NEW_TOKENS = 1500
BLOCK = 512
MAX_LEN = 768

SEVERITIES = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]
TACTICS = ["reconnaissance", "resource-development", "initial-access", "execution", "persistence",
           "privilege-escalation", "defense-evasion", "credential-access", "discovery",
           "lateral-movement", "collection", "command-and-control", "exfiltration", "impact"]
ENTITY_TYPES = ["CVE", "IP", "HASH", "URL", "ATTACK_ID", "MALWARE", "TOOL", "THREAT_ACTOR"]


def build_prompt(task, text, labels=None, question=None):
    # ner / classify / sum prompts are IDENTICAL to v1 so the v1 model keeps working.
    if task == "ner":
        ins = ("Extract all cybersecurity entities from the text. Allowed types: " + ", ".join(ENTITY_TYPES) +
               '. Return JSON like {"entities": [{"text": "...", "type": "..."}]} using only strings that appear in the text.')
    elif task == "classify":
        ins = ("Classify the text. Choose all labels that apply from: " + ", ".join(labels) +
               '. Return JSON like {"labels": ["..."]}.')
    elif task == "tech_map":
        ins = ('Map the text to the MITRE ATT&CK technique IDs it describes. Return JSON like '
               '{"techniques": ["T1059.001"]}. Use an empty list if none apply.')
    elif task == "brief":
        ins = ('Extract a threat profile from the text. Return JSON like {"actors": ["..."], "malware_tools": ["..."], '
               '"techniques": ["T1059.001"]} using only names that appear in the text and ATT&CK technique IDs.')
    elif task == "qa":
        ins = "Answer the question using only the context. If the context does not contain the answer, say so."
        return f"### Instruction:\n{ins}\n\n### Input:\nContext: {text}\nQuestion: {question}\n\n### Response:\n"
    else:
        ins = "Summarize the text in 1-2 sentences for a security analyst. Do not add facts that are not in the text."
    return f"### Instruction:\n{ins}\n\n### Input:\n{text}\n\n### Response:\n"

import glob, hashlib, json, math, os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from config import RAW_DIR, EXTRA_DIR


def load_corpus():
    recs = [json.loads(l) for l in open(f"{RAW_DIR}/corpus.jsonl", encoding="utf-8")]
    for f in glob.glob(f"{EXTRA_DIR}/*.txt"):  # drop your own APT reports / blogs here
        for para in open(f, encoding="utf-8", errors="ignore").read().split("\n\n"):
            if len(para.strip()) >= 200:
                recs.append({"source": "extra", "kind": "report", "text": para.strip(), "meta": {}})
    return recs


def is_heldout(text):  # deterministic ~2% held-out split shared by every script
    return int(hashlib.md5(text.encode()).hexdigest(), 16) % 50 == 0


def load_model(path):
    kw = {}
    if torch.cuda.is_available():
        kw["device_map"] = "auto"
        if os.environ.get("QUANT") == "4bit":
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16, bnb_4bit_quant_type="nf4")
        else:
            kw["torch_dtype"] = torch.float16
    tok = AutoTokenizer.from_pretrained(path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok, AutoModelForCausalLM.from_pretrained(path, **kw).eval()


@torch.no_grad()
def generate(model, tok, prompt, max_new_tokens=256):
    enc = tok(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
    return tok.decode(out[0][enc.input_ids.shape[1]:], skip_special_tokens=True)


def parse_json(s):
    i = s.find("{")
    if i < 0:
        return None
    try:
        return json.JSONDecoder().raw_decode(s[i:])[0]
    except Exception:
        return None


@torch.no_grad()
def bits_per_char(model, tok, texts, block=512):
    """Tokenizer-independent LM quality metric (approximate), so base vs extended tokenizer are comparable."""
    bits = chars = 0
    for t in texts:
        ids = tok(t, add_special_tokens=False, return_tensors="pt").input_ids[:, :block].to(model.device)
        if ids.shape[1] < 8:
            continue
        loss = model(input_ids=ids, labels=ids).loss.item()
        bits += loss * (ids.shape[1] - 1) / math.log(2)
        chars += len(tok.decode(ids[0]))
    return bits / max(chars, 1)

"""Step 2: learn a cyber-domain vocabulary, add whole-word tokens to the base tokenizer, resize + smart-init embeddings."""
import collections, json, re, torch
from transformers import AddedToken, AutoModelForCausalLM, AutoTokenizer
from config import *
from common import load_corpus, is_heldout

recs = load_corpus()
train = [r["text"] for r in recs if not is_heldout(r["text"])]
held = [r["text"] for r in recs if is_heldout(r["text"])]
base = AutoTokenizer.from_pretrained(BASE_MODEL)

# (a) train a domain BPE tokenizer on the corpus
domain = base.train_new_from_iterator((train[i:i + 500] for i in range(0, len(train), 500)), vocab_size=20000)

# (b) candidates: whole words the domain tokenizer keeps intact but the base tokenizer shatters
counts = collections.Counter(w for t in train for w in re.findall(r"[A-Za-z][A-Za-z0-9\-_.]{3,}", t))
cands = {}
for tk in domain.get_vocab():
    if tk.startswith("Ġ"):
        w = tk[1:]
        if len(w) >= 5 and re.fullmatch(r"[A-Za-z0-9\-_.]+", w):
            cands[w] = None
gaz = json.load(open(f"{RAW_DIR}/gazetteer.json"))
for names in gaz.values():                      # malware / tool / actor names
    for n in names:
        if " " not in n and len(n) >= 5:
            cands[n] = None
scored = []
for w in cands:
    pieces = len(base.tokenize(" " + w))
    if pieces >= 3 and counts[w] >= 3:
        scored.append((counts[w] * (pieces - 1), w))
new_words = [w for _, w in sorted(scored, reverse=True)[:N_NEW_TOKENS]]
print("Adding", len(new_words), "tokens, e.g.", new_words[:15])

orig = AutoTokenizer.from_pretrained(BASE_MODEL)
tok = AutoTokenizer.from_pretrained(BASE_MODEL)
tok.add_tokens([AddedToken(w, single_word=True, normalized=False) for w in new_words])
if tok.pad_token is None:
    tok.pad_token = tok.eos_token

# (c) extend the model; initialise each new embedding as the mean of its old sub-word embeddings
model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=torch.float32)
cur = model.get_input_embeddings().weight.shape[0]
if len(tok) > cur:
    model.resize_token_embeddings(len(tok), pad_to_multiple_of=64)
inp, outp = model.get_input_embeddings().weight, model.get_output_embeddings().weight
with torch.no_grad():
    for w in new_words:
        nid = tok.convert_tokens_to_ids(w)
        old = orig(w, add_special_tokens=False).input_ids
        inp[nid] = inp[old].mean(0)
        outp[nid] = outp[old].mean(0)
model.save_pretrained(EXT_DIR); tok.save_pretrained(EXT_DIR)


def fertility(t, texts):
    toks = sum(len(t(x, add_special_tokens=False).input_ids) for x in texts)
    return toks / sum(len(x.split()) for x in texts)


fb, fe = fertility(orig, held), fertility(tok, held)
rep = {"added_tokens": len(new_words), "fertility_base": fb, "fertility_extended": fe,
       "token_reduction_pct": 100 * (1 - fe / fb), "examples": new_words[:30]}
os.makedirs("results", exist_ok=True)
json.dump(rep, open("results/tokenizer_report.json", "w"), indent=2)
print(f"Tokens per word: {fb:.2f} -> {fe:.2f} ({rep['token_reduction_pct']:.1f}% fewer tokens)")

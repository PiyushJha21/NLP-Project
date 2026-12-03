"""Hindi/Bengali climate-stance ensemble. Usage:
  python predict.py --input test.csv --group_id 07            # -> output_07.csv  (columns: Id,label)
Needs models/ (ensemble_config.json + one folder per model) produced by the training notebook.
"""
import argparse, gc, json, os, re, unicodedata
import numpy as np, pandas as pd, torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification, DataCollatorWithPadding

ID_NAMES = ['id', 'Id', 'ID', 'index', 'Index']
TEXT_NAMES = ['comment', 'Comment', 'text', 'Text', 'comment_text', 'sentence', 'Sentence', 'content']

def clean(t):
    t = unicodedata.normalize('NFC', str(t)); t = re.sub(r'http\S+|www\.\S+', ' ', t); t = re.sub(r'@\w+', ' ', t)
    t = re.sub(r'[​‌‍﻿]', '', t); t = re.sub(r'(.)\1{3,}', r'\1\1\1', t)
    return re.sub(r'\s+', ' ', t).strip()

def build(cfg, claim, texts):
    if cfg['kind'] == 'llm':
        return [f'Claim: {claim}\nYouTube comment: {t}\nDoes the comment agree (Favour), disagree (Against) or have no clear stance (None) toward the claim?\nAnswer:' for t in texts], None
    return list(texts), [claim] * len(texts)

LOAD_4BIT = False

def load(mdir, key, cfg, dev):
    path = os.path.join(mdir, key); tok = AutoTokenizer.from_pretrained(path)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    if cfg['kind'] == 'llm':
        from peft import PeftModel
        kw = {}
        if LOAD_4BIT:   # fits a 16 GB GPU (RTX 4080); slight accuracy drift vs bf16
            from transformers import BitsAndBytesConfig
            kw = dict(quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.bfloat16), device_map={'': 0})
        m = AutoModelForSequenceClassification.from_pretrained(cfg['name'], num_labels=3, torch_dtype=torch.bfloat16, **kw); m.config.pad_token_id = tok.pad_token_id
        m = PeftModel.from_pretrained(m, path)
        if LOAD_4BIT: return tok, m.eval()
    else:
        m = AutoModelForSequenceClassification.from_pretrained(path)
    return tok, m.to(dev).eval()

@torch.no_grad()
def probs(tok, m, cfg, claim, texts, max_len, dev, bs=32):
    a, b = build(cfg, claim, texts); ml = max_len + (48 if cfg['kind'] == 'llm' else 0)
    e = tok(a, b, truncation=True, max_length=ml) if b else tok(a, truncation=True, max_length=ml)
    data = [{k: e[k][i] for k in e.keys()} for i in range(len(a))]; coll = DataCollatorWithPadding(tok, pad_to_multiple_of=8)
    order = np.argsort([len(d['input_ids']) for d in data]); out = []
    for i in range(0, len(data), bs):
        x = coll([data[j] for j in order[i:i + bs]]).to(dev)
        with torch.autocast(dev, dtype=torch.bfloat16): lg = m(**x).logits
        out.append(torch.softmax(lg.float(), -1).cpu().numpy())
    P = np.concatenate(out); R = np.zeros_like(P); R[order] = P; return R

class Ensemble:
    def __init__(self, mdir='models', keep_loaded=False):
        self.mdir = mdir; self.cfg = json.load(open(os.path.join(mdir, 'ensemble_config.json'))); self.dev = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.keep = keep_loaded; self.loaded = {}
    def predict_proba(self, texts):
        c = self.cfg; texts = [clean(t) for t in texts]; z = np.zeros((len(texts), len(c['labels'])))
        for n, w in zip(c['names'], c['weights']):
            if n in self.loaded: tok, m = self.loaded[n]
            else: tok, m = load(self.mdir, n, c['models'][n], self.dev)
            z += w * np.log(probs(tok, m, c['models'][n], c['claim'], texts, c['max_len'], self.dev) + 1e-9)
            if self.keep: self.loaded[n] = (tok, m)
            else: del tok, m; gc.collect(); torch.cuda.empty_cache()
        z += np.array(c['bias']); z = np.exp(z - z.max(1, keepdims=True)); return z / z.sum(1, keepdims=True)
    def predict(self, texts):
        P = self.predict_proba(texts); return [self.cfg['labels'][i] for i in P.argmax(1)], P

def pick(df, names, what):
    for n in names:
        if n in df.columns: return n
    raise SystemExit(f'Could not find the {what} column in {list(df.columns)}; pass --{what}_col')

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--input', required=True); ap.add_argument('--group_id', required=True); ap.add_argument('--models', default='models')
    ap.add_argument('--id_col'); ap.add_argument('--text_col'); ap.add_argument('--out_dir', default='.'); ap.add_argument('--load_4bit', action='store_true', help='Qwen in 4-bit (16 GB GPUs)'); a = ap.parse_args(); LOAD_4BIT = a.load_4bit
    df = pd.read_csv(a.input, keep_default_na=False); ic = a.id_col or pick(df, ID_NAMES, 'id'); tc = a.text_col or pick(df, TEXT_NAMES, 'text')
    labels, _ = Ensemble(a.models).predict(df[tc].tolist())            # input order is preserved
    out = pd.DataFrame({'Id': df[ic].values, 'label': labels}); path = os.path.join(a.out_dir, f'output_{a.group_id}.csv'); out.to_csv(path, index=False)
    print(f'wrote {path}: {len(out)} rows'); print(out['label'].value_counts(normalize=True).round(3).to_string())

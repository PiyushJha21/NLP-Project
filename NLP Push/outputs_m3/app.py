"""Web demo: python app.py  -> http://<host>:7860  (single comment, or upload a CSV and download output csv)"""
import gradio as gr, pandas as pd, tempfile, os
import os, predict
from predict import Ensemble, ID_NAMES, TEXT_NAMES, pick
predict.LOAD_4BIT = os.environ.get('LOAD_4BIT') == '1'   # LOAD_4BIT=1 python app.py  on a 16 GB GPU
ens = Ensemble('models', keep_loaded=True)

def one(text):
    if not text.strip(): return {}
    lab, P = ens.predict([text]); return {l: float(p) for l, p in zip(ens.cfg['labels'], P[0])}

def batch(file):
    df = pd.read_csv(file.name, keep_default_na=False); ic, tc = pick(df, ID_NAMES, 'id'), pick(df, TEXT_NAMES, 'text')
    lab, _ = ens.predict(df[tc].tolist()); out = pd.DataFrame({'Id': df[ic], 'label': lab}); p = os.path.join(tempfile.mkdtemp(), 'predictions.csv'); out.to_csv(p, index=False); return p

with gr.Blocks(title='Hindi/Bengali Climate Stance') as demo:
    gr.Markdown('## Stance toward: *"Climate change and global warming is a serious concern."*  (Favour / Against / None)')
    with gr.Tab('Single comment'):
        t = gr.Textbox(label='Hindi or Bengali comment', lines=3); o = gr.Label(label='Stance'); gr.Button('Predict').click(one, t, o)
    with gr.Tab('CSV upload'):
        f = gr.File(label='CSV with an id column and a comment/text column'); r = gr.File(label='Predictions'); gr.Button('Run').click(batch, f, r)
demo.launch(server_name='0.0.0.0', server_port=7860)

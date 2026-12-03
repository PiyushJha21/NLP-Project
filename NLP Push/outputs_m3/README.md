# Hindi & Bengali Climate-Change Stance Detection (AISoMe 2026 / FIRE 2026, CSET 346)

Classify a Hindi or Bengali YouTube comment as **Favour / Against / None** toward
*"Climate change and global warming is a serious concern."* Metric: Macro-F1.

![architecture](docs/architecture.png)

## Approach
English human-labelled stance tweets (SemEval-2016 Task 6) are translated to Hindi/Bengali (NLLB-200 1.3B), extended with
LLM-generated comments (Qwen2.5-7B-Instruct, judge-filtered) and scraped YouTube comments (LLM-judge pseudo-labels).
Four classifiers (XLM-R-large x2 seeds, MuRIL-large, Qwen2.5-7B + LoRA) are combined by a weighted log-probability ensemble with per-class offsets.
Dev Macro-F1 (translated SemEval test split, 325 rows): single models 0.595-0.660, ensemble 0.699 (tuned on dev; real YouTube performance not measured).

## Files
| File | Purpose |
|---|---|
| `notebooks/` | Full training notebook (data building -> training -> ensemble) |
| `predict.py` | Batch inference: `python predict.py --input test.csv --group_id <ID>` -> `output_<ID>.csv` (`Id,label`) |
| `app.py` | Gradio web demo (single comment or CSV upload) |
| `models/` | Saved weights + `ensemble_config.json` (not in git; see below) |
| `data/` | Training data CSVs (translated, synthetic, YouTube pseudo-labelled) |

## Run
```bash
pip install -r requirements.txt
python predict.py --input test.csv --group_id <ID>     # GPU recommended (A100/24GB+ for the 7B model)
python app.py                                          # demo on :7860
```
Model weights: [LINK TO DRIVE / HF HUB HERE].  Input CSV needs an id column (`id`/`Id`) and a text column (`comment`/`text`); override with `--id_col/--text_col`.

## Data disclosure
- **External dataset:** SemEval-2016 Task 6 (climate target) via Hugging Face `cardiffnlp/tweet_eval`, human labels, machine-translated to Hindi/Bengali.
- **GenAI-generated data:** synthetic comments written and judged by Qwen2.5-7B-Instruct; text translated with NLLB-200.
- **Web scraping:** YouTube comments (Hindi/Bengali climate queries) via YouTube Data API v3 / yt-dlp / youtube-comment-downloader; labelled by the LLM judge, no human labels.
- **Annotation scheme:** Favour = agrees climate change is a serious concern; Against = disagrees/denies/downplays; None = neutral, unrelated or no clear stance.
- **Statistics:** training set 2,038 rows (Against 249 / Favour 736 / None 1,053; Hindi 1,191 / Bengali 847); dev 325 rows.

## Team
[TEAM NAME / GROUP ID] - [Member 1-4, contributions]

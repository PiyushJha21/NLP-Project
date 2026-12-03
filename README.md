# Climate Change Stance Detection in Hindi and Bengali

This repository contains an NLP pipeline for stance detection on climate change and global warming in Hindi and Bengali.

- **Claim:** *"Climate change and global warming is a serious concern."*
- **Labels:** `Against` | `Favour` | `None`
- **Primary Metric:** Macro-F1

---

## Primary Notebook

- **`FINAL_stance_hi_bn-3.ipynb`**: Primary and latest complete notebook containing data loading, synthetic data generation, pre-trained transformer fine-tuning (MuRIL-large, XLM-RoBERTa-large, Qwen2.5-7B with LoRA), ensembling, and evaluation.
- `FINAL_stance_hi_bn-2.ipynb` and `V2_stance_hi_bn.ipynb`: Earlier iterative versions preserved for reference.

---

## Runtime & Hardware Requirements

- **GPU Required:** A CUDA-enabled NVIDIA GPU with high VRAM is required for the full training pipeline (fine-tuning MuRIL-large, XLM-RoBERTa-large, and Qwen2.5-7B LoRA).
- **Recommended Setup:** NVIDIA A100 GPU (40GB or 80GB) with `bfloat16` support. Estimated runtime is approximately 1.5 to 2 hours.
- **Local Machine Status:** Local execution on non-CUDA machines (such as macOS or systems without NVIDIA GPUs) will fail at the GPU assertion cell (`assert torch.cuda.is_available()`). The full training run has **not** been executed locally.

---

## How to Run in Google Colab (Recommended)

1. Upload or clone this repository to your Google Drive or Colab environment:
   ```bash
   git clone <YOUR_GITHUB_REPO_URL>
   %cd NLP_Project
   ```
2. Enable GPU acceleration:
   - Go to **Runtime** > **Change runtime type**
   - Select **GPU** (A100 recommended, or V100/T4 with reduced batch size or Qwen disabled)
3. (Optional) Set your YouTube API Key in environment or a `.env` file if scraping additional live comments:
   ```python
   import os
   os.environ["YOUTUBE_API_KEY"] = "your_key_here"  # Optional
   ```
4. Open and run `FINAL_stance_hi_bn-3.ipynb` from top to bottom. Existing datasets in `data/` are automatically reused to prevent redundant API calls and translations.

---

## Environment Variables & Configuration

- Copy `.env.example` to `.env` to configure local environment variables if needed:
  ```bash
  cp .env.example .env
  ```
- **`YOUTUBE_API_KEY`**: Optional. Used only if scraping additional YouTube comments. If left empty, the pipeline will fallback to scraping without an API key or reuse existing cached data in `data/`.

---

## Project Structure

```
├── FINAL_stance_hi_bn-3.ipynb     # Primary notebook
├── FINAL_stance_hi_bn-2.ipynb     # Earlier notebook version
├── V2_stance_hi_bn.ipynb          # Earlier notebook version
├── Round2_Progress_Report.pdf     # Project progress report
├── README.md                      # Project documentation
├── .env.example                   # Template for environment variables
├── .gitignore                     # Git exclusion rules
├── data/                          # Dataset files (synthetic, translated, YouTube)
│   ├── real_youtube_to_label.csv
│   ├── synthetic.csv
│   ├── synthetic_v2.csv
│   ├── translated.csv
│   ├── translated_v2.csv
│   ├── youtube_labelled.csv
│   ├── youtube_labelled_v2.csv
│   └── youtube_raw.csv
└── *.csv / *.png                  # Pre-computed evaluation metrics and confusion matrices
```

---

## Known Limitations

- Running Qwen2.5-7B LoRA requires substantial GPU memory. On lower-tier GPUs (e.g. T4 with 16GB VRAM), adjust `bs` (batch size) or toggle `on=False` for `'qwen7b_lora'` under `MODELS` config for a faster, lower-memory run.
- Scraping without a YouTube API key is subject to rate limiting and IP blocking by YouTube.


---

## Model Weights

The pretrained model weights are hosted on Google Drive because of their large file size (approximately 5.1 GB).

**Download:** [models.tar.gz](https://drive.google.com/file/d/1LKiz0Ghd9MzaboXpMdLKI7h7TrU8DvJ-/view?usp=sharing)

### Setup

1. Download `models.tar.gz` from Google Drive.
2. Extract the archive.
3. Place the extracted model files in the directory expected by the inference script or notebook.
4. Install the required dependencies:

```bash
pip install -r requirements.txt
```

**Note:** The model archive is hosted externally and is not included in this GitHub repository.

---

## Project Setup and Execution Guide

For complete installation instructions, model extraction, GPU configuration, inference, and demo execution, see:

**[PROJECT HANDOFF GUIDE](PROJECT_HANDOFF_GUIDE.md)**

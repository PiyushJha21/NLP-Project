# Project Handoff Guide: Setup, Model Files, and How to Run

This guide explains how to set up and run the Hindi/Bengali
climate-change stance-detection project from this repository.

> **Important:** The repository contains code, notebooks, data, and
> evaluation outputs. The trained model archive is hosted separately on
> Google Drive because it is approximately **5.1 GB** and is not
> committed to GitHub.

## 1. What you need

  ----------------------------------------------------------------------------------------------------------------------------------------------
  Item                    Where to get it                                                                                Purpose
  ----------------------- ---------------------------------------------------------------------------------------------- -----------------------
  Project code and data   [GitHub repository](https://github.com/PiyushJha21/NLP-Project)                                Inference code, demo,
                                                                                                                         notebook, CSV files,
                                                                                                                         plots, and
                                                                                                                         documentation

  `models.tar.gz`         [Google Drive model                                                                            Trained model folders
                          archive](https://drive.google.com/file/d/1LKiz0Ghd9MzaboXpMdLKI7h7TrU8DvJ-/view?usp=sharing)   and ensemble
                                                                                                                         configuration

  Python environment      Your computer                                                                                  Runs the scripts

  NVIDIA GPU with         Recommended for inference                                                                      Needed for practical
  supported CUDA/PyTorch                                                                                                 use of the full
                                                                                                                         ensemble, especially
                                                                                                                         the Qwen 7B component
  ----------------------------------------------------------------------------------------------------------------------------------------------

The Google Drive file must be shared with **Anyone with the link --
Viewer** if other collaborators need to download it. If the link says
access denied, ask the project owner for access.

## 2. Clone the repository

Open a terminal and run:

``` bash
git clone https://github.com/PiyushJha21/NLP-Project.git
cd NLP-Project
```

The inference code and its requirements are in `NLP Push/outputs_m3/`.
Enter that directory:

``` bash
cd "NLP Push/outputs_m3"
```

Run the remaining project commands from this directory unless a step
says otherwise. This matters because `predict.py` and `app.py` use the
relative path `models/` by default.

## 3. Download and extract the model archive

1.  Open the [Google Drive model
    archive](https://drive.google.com/file/d/1LKiz0Ghd9MzaboXpMdLKI7h7TrU8DvJ-/view?usp=sharing).
2.  Download `models.tar.gz`. The archive is approximately 5.1 GB; allow
    the download to finish before extracting it.
3.  Put the downloaded archive somewhere you can locate, such as your
    Downloads folder.
4.  From the `NLP Push/outputs_m3/` directory, inspect the archive
    listing before extraction.

### macOS or Linux

If the archive is in your Downloads folder:

``` bash
tar -tzf ~/Downloads/models.tar.gz | head -30
```

Then extract it into the current `outputs_m3/` directory:

``` bash
tar -xzf ~/Downloads/models.tar.gz
```

### Windows (PowerShell)

Open PowerShell in the `NLP Push/outputs_m3/` directory. If the archive
is in Downloads:

``` powershell
tar -tzf "$HOME\Downloads\models.tar.gz" | Select-Object -First 30
tar -xzf "$HOME\Downloads\models.tar.gz"
```

### Check the extracted layout

The expected result is a `models/` directory under
`NLP Push/outputs_m3/`, containing at least:

``` text
outputs_m3/
├── predict.py
├── app.py
├── requirements.txt
├── data/
└── models/
    ├── ensemble_config.json
    ├── xlm.../
    ├── muril.../
    └── qwen.../
```

The model subfolder names are determined by the archive and the
`ensemble_config.json`; do not rename them.

Check that the configuration file exists:

``` bash
# macOS / Linux
ls -lh models/ensemble_config.json
```

``` powershell
# Windows PowerShell
Get-Item .\models\ensemble_config.json
```

If the check fails, do not run inference yet. The archive may have
extracted an extra enclosing folder. Locate `ensemble_config.json` and
move/copy the archive's `models` directory so that the final path is
exactly `NLP Push/outputs_m3/models/ensemble_config.json`. Keep the
model subfolder names unchanged.

## 4. Create a Python environment

Use Python 3.10 or 3.11 where possible, and create a virtual environment
inside `outputs_m3/`.

### macOS or Linux

``` bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

### Windows (PowerShell)

``` powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

If PowerShell blocks activation, use Command Prompt and run:

``` bat
.venv\Scripts\activate.bat
```

## 5. Install PyTorch and project dependencies

### NVIDIA GPU systems (recommended)

Install a PyTorch build that matches the CUDA support available for your
NVIDIA driver. The following is the CUDA 12.4 installation command used
in the project setup; use the official PyTorch installation selector if
your system needs a different build:

``` bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cu124
```

Then install the project requirements:

``` bash
python -m pip install -r requirements.txt
```

Verify that PyTorch can see the GPU:

``` bash
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'Not detected')"
```

For the full model ensemble, use a capable NVIDIA GPU and sufficient
system RAM and disk space. The Qwen2.5-7B component is memory-intensive.
A 40 GB or 80 GB A100 is a strong recommended setup; a 16 GB GPU may
require 4-bit loading and may run more slowly.

### macOS or CPU-only systems

The code selects CUDA when available and otherwise falls back to CPU.
However, the full ensemble includes large transformer models, including
a 7B model, so CPU-only execution can be extremely slow and may exceed
available memory. The project has not been validated as a full local run
on Apple Silicon/macOS. Use a suitable NVIDIA CUDA machine for the
complete workflow.

## 6. Run a practice prediction

The repository includes a small development-check CSV at
`data/dev_check.csv`. From the `outputs_m3/` directory, run:

``` bash
python predict.py --input data/dev_check.csv --group_id 00
```

The script should write:

``` text
output_00.csv
```

The output CSV contains two columns: `Id` and `label`. The input file
must have an ID column (for example, `id` or `Id`) and a text column
(for example, `comment` or `text`). The script also accepts explicit
column names through `--id_col` and `--text_col`.

If the command reports that a column cannot be found, inspect the CSV
header and pass the correct column names. Example:

``` bash
python predict.py --input data/dev_check.csv --group_id 00 --id_col id --text_col comment
```

Use the actual column names present in your input CSV; the example names
above may need to be changed.

## 7. Start the Gradio web demo

From the same `outputs_m3/` directory, with the virtual environment
activated and the models extracted:

``` bash
python app.py
```

Open this address in your browser:

<http://localhost:7860>

The demo provides: - **Single comment:** enter a Hindi or Bengali
comment and request a stance prediction. - **CSV upload:** upload a CSV
with an ID column and a comment/text column, then download the
prediction CSV.

Keep the terminal running while using the demo. Stop the server with
`Ctrl+C`.

The application is configured to listen on `0.0.0.0:7860`, which can
make it reachable from other devices on the same network depending on
firewall and network settings. Do not expose the service to the public
internet unless you have intentionally configured and secured that
access.

## 8. Run predictions on a real test file

Place the test CSV in the `outputs_m3/` directory, or provide its
full/relative path. Replace `<ID>` with the group ID supplied by the
instructor:

``` bash
python predict.py --input test.csv --group_id <ID>
```

The result is written as `output_<ID>.csv` in the current directory by
default. To choose another output directory, use `--out_dir`.

If the test CSV uses non-standard column names, specify them explicitly:

``` bash
python predict.py --input test.csv --group_id <ID> --id_col YOUR_ID_COLUMN --text_col YOUR_TEXT_COLUMN
```

Keep the input row order unchanged; the script writes predictions in the
same order as the input.

## 9. GPU memory options

The inference script supports optional 4-bit loading for the Qwen model:

``` bash
python predict.py --input data/dev_check.csv --group_id 00 --load_4bit
```

This option requires a compatible NVIDIA setup and the `bitsandbytes`
dependency. Quantization can change predictions slightly compared with
the full-precision/bfloat16 configuration. For final or official output,
use the unquantized configuration on sufficiently capable hardware when
possible.

For the Gradio app, set the environment variable before starting it:

### macOS / Linux shell

``` bash
LOAD_4BIT=1 python app.py
```

### Windows PowerShell

``` powershell
$env:LOAD_4BIT = "1"
python app.py
```

The 4-bit option is a memory-saving compromise, not a guarantee that
every 16 GB GPU will have enough memory. Close other GPU workloads if
you encounter out-of-memory errors.

## 10. Troubleshooting

  -------------------------------------------------------------------------------
  Problem                             What to check
  ----------------------------------- -------------------------------------------
  `models/ensemble_config.json` not   Confirm the archive was extracted so the
  found                               path is
                                      `outputs_m3/models/ensemble_config.json`.

  Model/tokenizer files not found     Check that every model folder named in
                                      `ensemble_config.json` exists under
                                      `models/`; do not rename folders.

  `torch.cuda.is_available()` is      Check the NVIDIA driver, PyTorch CUDA
  false                               build, and that the command is running in
                                      the intended virtual environment.

  CUDA out of memory                  Use a GPU with more VRAM, close other GPU
                                      processes, or try `--load_4bit` for
                                      prediction.

  `bitsandbytes` import or backend    Confirm the installed version and platform
  error                               support. 4-bit mode is optional; run
                                      without `--load_4bit` on hardware with
                                      sufficient VRAM.

  CSV ID/text column not found        Inspect the CSV header and pass `--id_col`
                                      and `--text_col` with the exact column
                                      names.

  First run is slow                   Model files may need to be loaded from disk
                                      or base models may be downloaded by the
                                      underlying model libraries. Ensure internet
                                      access and sufficient free disk space.

  Gradio page does not open           Keep `python app.py` running and open
                                      `http://localhost:7860` on the same
                                      machine.
  -------------------------------------------------------------------------------

## 11. What belongs on GitHub

Commit the source code, notebooks, small data files, documentation, and
evaluation outputs. Do **not** commit the extracted `models/` directory
or `models.tar.gz`; the repository's `.gitignore` excludes model files
and archives.

  -----------------------------------------------------------------------
  Include in GitHub                   Keep outside GitHub
  ----------------------------------- -----------------------------------
  `predict.py`, `app.py`,             `models/` (large trained weights)
  `requirements.txt`                  

  `M3_stance_hi_bn.ipynb`, README     `models.tar.gz`
  files                               

  Small CSV data and evaluation       Local virtual environment such as
  figures                             `.venv/`

  `PROJECT_HANDOFF_GUIDE.md`          Secrets, API keys, and private
                                      credentials
  -----------------------------------------------------------------------

The model archive link is documented in the repository README. Do not
put API keys or credentials in notebooks, source files, or commits.

## 12. Quick checklist

-   [ ] Clone the GitHub repository.
-   [ ] Enter `NLP Push/outputs_m3/`.
-   [ ] Download `models.tar.gz` from the linked Google Drive file.
-   [ ] Extract it and confirm `models/ensemble_config.json` exists.
-   [ ] Create and activate a Python virtual environment.
-   [ ] Install a compatible PyTorch build and `requirements.txt`.
-   [ ] Run the practice prediction and confirm `output_00.csv` is
    created.
-   [ ] Start `python app.py` and test the local Gradio page.
-   [ ] Use the instructor's test CSV and group ID for the final
    prediction file.

------------------------------------------------------------------------

## Project links

-   [GitHub repository](https://github.com/PiyushJha21/NLP-Project)
-   [Google Drive model
    archive](https://drive.google.com/file/d/1LKiz0Ghd9MzaboXpMdLKI7h7TrU8DvJ-/view?usp=sharing)

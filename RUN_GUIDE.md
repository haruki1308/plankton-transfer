---
title: "Plankton Transfer Learning — Complete Run Guide"
subtitle: "From zero to a filled report, poster and presentation"
---

# What you will end up with

When you finish this guide you will have:

- trained models for every experiment (E1–E4) on four public plankton datasets,
- `results/results.csv`, `results/summary.json` and all figures in `results/figures/`,
- **`Plankton_Report_filled.docx`** (and a PDF copy), **`Plankton_Poster_filled.pptx`** and **`Plankton_Final_Presentation_filled.pptx`**, with every number, figure and interpretation paragraph filled from *your* results.

**Time:** about 1 hour of setup and downloads, then 3–4 hours of unattended training on a free Colab GPU.

# What you need before you start

| Item | Why | Where |
|---|---|---|
| Google account | Google Drive + Google Colab (free GPU) | drive.google.com, colab.research.google.com |
| Free space on Google Drive | Project, dataset archives, checkpoints (~3 GB of checkpoints + the archives) | If space is short, see Troubleshooting T6 |
| Kaggle account | NDSB 2015 dataset | kaggle.com |
| NASA Earthdata account (optional) | PACE satellite map | urs.earthdata.nasa.gov |
| The 4 files I sent | `plankton-transfer.zip`, `Plankton_Report.docx`, `Plankton_Poster.pptx`, `Plankton_Final_Presentation.pptx` | this chat |

# Part 1 — Put the project on Google Drive

**Step 1.** Download `plankton-transfer.zip` from the chat and unzip it on your computer. You get a folder called `plankton-transfer`.

**Step 2.** Open drive.google.com → **My Drive** → drag the whole `plankton-transfer` folder in (or New → Folder upload). Wait for the upload to finish.

**Step 3.** Upload the three documents **into that same folder**, with exactly these names:

```
MyDrive/plankton-transfer/Plankton_Report.docx
MyDrive/plankton-transfer/Plankton_Poster.pptx
MyDrive/plankton-transfer/Plankton_Final_Presentation.pptx
```

The fill script looks for these exact names. Do not edit the documents yet — the yellow `{{...}}` markers must still be there.

**Step 4.** In Drive, create an empty folder **`MyDrive/plankton-data`**. Downloaded dataset archives are kept here so you only download them once.

# Part 2 — Open the notebook on a GPU

**Step 5.** In Drive, open `plankton-transfer/notebooks/colab_run_all.ipynb` → *Open with → Google Colaboratory*.
Then **Runtime → Change runtime type → Hardware accelerator: T4 GPU → Save**.

From here on, "run a cell" means click the ▶ button on its left (or Shift+Enter). Always run cells **top to bottom**.

**Step 5a — run Step A cell.** Allow the Drive access pop-up. The output should list the project files and show `Tesla T4`. If it says no GPU, redo the runtime setting in Step 5.

**Step 5b — run Step B cell** (2–4 minutes). The last line must say **`5 passed`**.

# Part 3 — Get the download links

**Step 6.** Get a *direct download link* for each dataset. Open each page in a browser, find the data file, right-click (long-press on phone) → **Copy link address**:

1. **WHOI-Plankton** — open `https://hdl.handle.net/10.1575/1912/7341`. The files are one zip per year (2006 … 2014). Copy the link of **2014.zip** (optionally also 2013.zip). One or two years is plenty because the project caps each class.
2. **ZooScanNet** — open `https://doi.org/10.17882/55741` (SEANOE). Copy the link of the image archive in the files list. It is large; check your Drive space (T6).
3. **ZooLake** — open `https://doi.org/10.25678/0004DY` (Eawag). Copy the link of the image data archive.

Paste each link between the quotes in the **Step C** cell, e.g. `WHOI_URLS = ['https://...2014.zip']`, then run the cell.

**Check:** the `ls -lh` at the end must show sizes in **MB or GB**. If a file is only a few **KB**, the link was a web page, not the file — see T1.

**Step 7. Kaggle (NDSB 2015).**

1. Sign in at kaggle.com, open `https://www.kaggle.com/c/datasciencebowl` → **Rules** tab → **I Understand and Accept**. (Without this the download fails with 403.)
2. Click your profile picture → **Settings** → **API** → **Create New Token**. A file `kaggle.json` downloads.
3. Run the **Kaggle** cell in the notebook and choose `kaggle.json` when it asks. It downloads `train.zip` into `MyDrive/plankton-data/ndsb`.

**Step 8 (optional). NASA Earthdata for PACE.** Register free at `https://urs.earthdata.nasa.gov/users/new`. You will type the username and password in Step 11. Skip this step and Step 11 if you don't want the satellite map; the report then says no granules were processed.

# Part 4 — Prepare the images

**Step 9. Run the Step D cell.** It unzips everything to Colab's fast local disk and prints a file count per dataset, for example:

```
whoi        180,000 files
zooscan   1,400,000 files
zoolake      18,000 files
ndsb         30,000 files
```

(Your counts will differ.) A dataset showing `0 files` was not downloaded — go back to Step 6/7. You can continue with three datasets, but four gives the full 4 × 4 matrix.

**Step 10. Run the Step F cell** ("check the class mapping"). It prints a table of classes per dataset and the *unmapped* raw class names. Unmapped names are dropped on purpose (mixtures, unknowns, rare taxa). If an important group is missing (for example copepods appear only as unmapped), open `configs/taxonomy.yaml`, add the raw name to the matching rule, and run Step F again.

**Step 11 (optional). Run the Step E cell** (PACE). Type your Earthdata username and password when asked. It downloads up to 5 OCI Level-2 granules for June 2025 over the WHOI study region into `data/pace/`.

# Part 5 — Train and fill everything

**Step 12. Run the Step G cell:** `bash scripts/run_all.sh configs/fast.yaml`. It runs six stages and prints a header for each:

| Stage | What happens | Approx. time on T4 |
|---|---|---|
| 1/6 Preparing data | indexes + 70/15/15 splits | 2 min |
| 2/6 Training and evaluating | E1 scratch CNN, E2 linear probe and E3 fine-tuning for 3 backbones × 4 sources, then E4 few-shot (5/10/20%) | 3–4 h |
| 3/6 Domain-shift analysis | features, MMD, A-distance, t-SNE | 5 min |
| 4/6 PACE summary | chlorophyll-a statistics + map (if Step 11 was done) | 1 min |
| 5/6 Figures and summary | `results/summary.json` + all figures + interpretation text | 1 min |
| 6/6 Filling documents | writes the three `_filled` files and fixes the report's page numbers | 3 min |

While stage 2 runs you will see lines like `[finetune] epoch 3/6 loss 0.81 val macro-F1 0.74` and `E3 convnext_tiny whoi->ndsb: macro-F1 ...`. Keep the browser tab open.

**Step 13. If Colab disconnects** (it can after a few hours): reconnect, then run **Step A, Step B, Step D** and **Step G** again. Every finished experiment is saved in `results/results.csv` and `results/checkpoints/` on Drive, so it continues where it stopped. Do **not** delete the `results` folder.

**Step 14. Run the Step H cell.** It prints `summary.json` and shows every figure. Check that:

- `fig_matrix.png` shows a 4 × 4 heat map (a dash means the two datasets shared fewer than two groups — expected for some pairs),
- `INTERP_...` entries are full sentences (not `–`).

# Part 6 — Collect and check the filled files

**Step 15.** In Drive, open `MyDrive/plankton-transfer/`. Download:

```
Plankton_Report_filled.docx      (+ Plankton_Report_filled.pdf)
Plankton_Poster_filled.pptx
Plankton_Final_Presentation_filled.pptx
```

**Step 16. Check the report** (open the .docx in Word):

1. Search for `{{` — there should be no matches. If any remain, see T7.
2. Search for `[` + `Designation` — none should remain (the certificate uses blank signature lines, as in the department sample).
3. The **Table of Contents / List of Tables / List of Figures** page numbers were recalculated in stage 6/6. Spot-check two entries against the page footers. If LibreOffice was not available, fix them by hand (T8).
4. Read Chapter 5 and the Conclusion. The interpretation paragraphs were generated from your numbers; reword anything you want in your own style.
5. Read the **Declaration** page and confirm the wording with your guide before signing.
6. Optional: remove leftover yellow highlighting — select all (Ctrl+A) → Home → Text Highlight Color → No Color.

**Step 17. Check the poster and the deck** (PowerPoint or Google Slides):

1. Poster: the heat map is in "Expected Results" and the three number cards show values.
2. Deck: slides 12–13 (results) show the matrix, few-shot and distance figures and the key numbers; slide 16 (timeline) says *Completed* everywhere.
3. Search each file for `{{` — none should remain.

**Step 18. Rename** the files if you like (e.g. remove `_filled`) and submit/print. Poster size is A1 (23.39 × 33.11 in); export it from PowerPoint as PDF for printing.

# Part 7 — Run the demo app (for the viva)

**Step 19.** On your laptop (Windows/macOS/Linux, Python 3.10+), download the whole `MyDrive/plankton-transfer` folder (it now contains `results/checkpoints/`).

**Step 20.** Open a terminal in that folder and run:

```
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

**Step 21.** The browser opens at `http://localhost:8501`. Choose a model (e.g. `E3_convnext_tiny_whoi.pt`), upload any plankton image from `data/raw` or from the internet, and show the top-3 prediction, the cross-dataset table and the PACE map. A CPU is enough for the demo.

# Optional — full-size run

`configs/fast.yaml` uses 800 images per class and fewer epochs so it fits in one afternoon. For the larger run used in the report's Appendix B settings, replace `configs/fast.yaml` with `configs/default.yaml` in Step G (about 3× longer). Use a fresh `results` folder (rename the old one) so the two runs are not mixed.

# Troubleshooting

**T1 — a downloaded file is only a few KB.** The link pointed to a web page. Download the file in your browser instead, then upload it into `MyDrive/plankton-data/<whoi|zooscan|zoolake>/` and continue with Step 9.

**T2 — Kaggle 403 Forbidden.** You did not accept the competition rules (Step 7.1), or `kaggle.json` belongs to another account.

**T3 — `CUDA out of memory`.** Open `configs/fast.yaml`, change `batch_size: 64` to `batch_size: 32`, save, run Step G again.

**T4 — `No indexes found. Run scripts/prepare_data.py first.`** Step D was not run in this session (the images live on the temporary disk). Run Steps A, B, D, then G.

**T5 — a dataset has 0 or very few classes after Step F.** The folder layout is different from expected. The class name must be the folder that directly contains the images (folders called `train`, `images`, `imgs`, `data`, `training_data` are skipped automatically). Check with `!find data/raw/<name> -maxdepth 3 -type d | head`.

**T6 — Drive is full.** In Step A change `DL = '/content/drive/MyDrive/plankton-data'` to `DL = '/content/dl'`. Archives are then kept on Colab's own disk (about 100 GB) but are lost when the session ends, so you would download again after a disconnect.

**T7 — `tokens still unfilled` after stage 6/6.** The listed numbers came from an experiment that did not run (for example few-shot rows when E4 was interrupted). Run Step G again until it finishes; the fill step is repeated automatically. A figure that could not be produced (e.g. PACE skipped) is replaced by a short note instead of a blank box.

**T8 — page numbers in the Table of Contents are off.** Run `!python scripts/update_toc.py Plankton_Report_filled.docx` in a new cell (needs Step B), or correct the numbers by hand in Word from the page footers.

**T9 — Colab says "You cannot connect to a GPU".** Free GPU quota is used up for the day. Wait a few hours, or use another Google account (share the Drive folder with it), or a local machine with an NVIDIA GPU (Appendix).

# Appendix — running on your own GPU instead of Colab

```
cd plankton-transfer
pip install -r requirements.txt
# put the unzipped datasets in data/raw/whoi, data/raw/zooscan, data/raw/zoolake, data/raw/ndsb
# copy the three documents into this folder
# (Linux/macOS) for the page-number step also install LibreOffice and poppler
bash scripts/run_all.sh configs/fast.yaml
```

On Windows run the six commands inside `scripts/run_all.sh` one by one in the same order.

# Appendix — what each file does

| File | Purpose |
|---|---|
| `notebooks/colab_run_all.ipynb` | The notebook used in this guide |
| `scripts/run_all.sh` | Runs all six stages |
| `scripts/prepare_data.py` | Maps raw labels to 9 groups, caps classes, makes splits |
| `scripts/run_experiments.py` | Trains and evaluates E1–E4; resumable |
| `scripts/analyse_domain_shift.py` | MMD, proxy A-distance, t-SNE |
| `scripts/pace_context.py` | PACE OCI L2 download and chlorophyll-a summary |
| `scripts/make_figures.py` | Figures, `summary.json`, interpretation sentences |
| `scripts/fill_documents.py` | Puts numbers and figures into the report, poster and deck |
| `scripts/update_toc.py` | Recalculates the report's TOC / list page numbers |
| `configs/fast.yaml`, `configs/default.yaml` | Experiment settings |
| `configs/taxonomy.yaml` | Label-mapping rules |
| `app/streamlit_app.py` | Demo application |
| `tests/test_core.py` | Unit tests (Step B) |

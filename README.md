# Cross-Dataset Transfer Learning for Marine Plankton Image Classification

Minor Project, B.Tech Computer Science & Engineering, School of Technology, Pandit Deendayal Energy University.
Shardul Jani (23BCP225) · Rudra Kher (23BCP272) · Guide: Dr. Pooja Shah

The project trains plankton image classifiers with transfer learning and measures how well a model
trained on one public dataset (one imaging instrument) works on other datasets. The drop in accuracy
between the training dataset and a new one is the **domain shift** this project quantifies.

```
data/raw/<dataset>/...  ──prepare_data──▶  data/index/*.csv  (harmonised labels + splits)
                                               │
                         run_experiments ◀─────┘   E1 scratch CNN · E2 linear probe · E3 fine-tune · E4 few-shot
                                │
                     results/results.csv ──▶ make_figures ──▶ results/summary.json + figures/*.png
                                │                                     │
      analyse_domain_shift (MMD, A-distance, t-SNE)        fill_documents ──▶ report / poster / deck
      pace_context (PACE OCI L2 chlorophyll-a)
      app/streamlit_app.py (demo)
```

**Step-by-step instructions: see `RUN_GUIDE.pdf` / `RUN_GUIDE.md`.**

## 1. Setup

Google Colab with a T4 or better GPU is enough. Locally: Python 3.10+ and a CUDA GPU.

```bash
pip install -r requirements.txt
python -m pytest -q          # 5 tests for taxonomy, indexing and metrics (no GPU needed)
```

`notebooks/colab_run_all.ipynb` runs every step below in order on Colab, saving to Google Drive so a
disconnect does not lose work.

## 2. Get the data

Put each dataset in its own folder under `data/raw/`. The class of an image is its parent folder name
(generic folders like `training_data/` or `train/` are skipped automatically).

| Folder | Dataset | Where to get it | Notes |
|---|---|---|---|
| `data/raw/whoi/` | WHOI-Plankton (IFCB, Martha's Vineyard) | Sosik et al., WHOAS, doi:10.1575/1912/7341 | One zip per year. **Two or three years are plenty** (e.g. 2013, 2014); unzip them into `whoi/`. |
| `data/raw/zooscan/` | ZooScanNet (ZooScan, Bay of Villefranche) | Elineau et al., SEANOE, doi:10.17882/55741 | Unzip the image archive; class folders sit at the top level. |
| `data/raw/zoolake/` | ZooLake (dark-field camera, Lake Greifensee) | Kyathanahally et al., Eawag, doi:10.25678/0004DY | Class folders contain `training_data/`. |
| `data/raw/ndsb/` | Kaggle National Data Science Bowl 2015 (ISIIS) | `kaggle competitions download -c datasciencebowl` then unzip `train.zip` | Needs a Kaggle account and accepting the competition rules. |

```bash
python scripts/prepare_data.py
```

This maps every raw class to the shared taxonomy in `configs/taxonomy.yaml` (Copepoda, Cladocera,
Rotifera, Chaetognatha, Appendicularia, Diatom, Dinoflagellate, Ciliate, Detritus), caps each class at
3,000 images, and writes stratified 70/15/15 splits to `data/index/`. Raw classes that matched no rule
are listed in `data/index/unmapped_<dataset>.txt`. **Read these lists once** and add rules to
`taxonomy.yaml` if anything important was dropped.

## 3. Run the experiments

```bash
python scripts/run_experiments.py --quick                     # 5-minute smoke test first
python scripts/run_experiments.py                             # full matrix
```

| ID | Model | What it tests |
|---|---|---|
| E1 | Small 4-block CNN from scratch | Baseline without transfer learning |
| E2 | ImageNet backbone frozen, linear head | Are generic ImageNet features enough? |
| E3 | Two-stage fine-tuning (head, then whole network) | Full transfer learning |
| E4 | E3 model + 5 / 10 / 20 % of target labels | How much labelling closes the domain gap |

Backbones: ResNet-50, EfficientNet-B0, ConvNeXt-Tiny (`timm`, ImageNet weights).
Training: AdamW, cosine schedule, class-weighted cross-entropy with label smoothing, rotation/flip/scale
augmentation, aspect-preserving padding, early stopping on validation macro-F1, mixed precision.

**Cross-dataset evaluation is done on the classes the two datasets share.** For a source→target pair,
target test images of shared classes are classified with the arg-max over shared classes only, and the
in-domain reference (`src_shared_f1`) is computed the same way on the source test set, so
ΔF1 = `src_shared_f1 − macro_f1` compares like with like. Pairs sharing fewer than 2 classes are skipped.

Every finished row is appended to `results/results.csv`; re-running skips finished rows and reuses
checkpoints in `results/checkpoints/`. Rough cost on a Colab T4 with the default caps: about 10–20 min
per (backbone, source) model, so the whole matrix is a few sessions. To cut time, run only the best
backbone first: `--backbones convnext_tiny`.

## 4. Analyse

```bash
python scripts/analyse_domain_shift.py --backbone convnext_tiny     # MMD, proxy A-distance, t-SNE
python scripts/make_figures.py                                        # summary.json + figures
```

Optional satellite context (free NASA Earthdata login):

```bash
python scripts/pace_context.py download --start 2025-06-01 --end 2025-06-30
python scripts/pace_context.py summarise
```

## 5. Put the results into the report, poster and slides

The report, poster and final deck contain tokens like `{{CROSS_E3}}` and figure slots like
`{{FIG:fig_matrix}}`. After step 4:

```bash
python scripts/fill_documents.py Plankton_Report.docx Plankton_Poster.pptx Plankton_Final_Presentation.pptx
```

It writes `*_filled.*` copies. The interpretation paragraphs in Chapter 5, the abstract finding and the
conclusion take-away are generated from your numbers by `make_figures.py`, so nothing is left blank.
Read them once and adjust wording if you like. In Word, right-click the table of contents → Update Field.

**Shortcut:** `bash scripts/run_all.sh configs/fast.yaml` runs steps 2–5 in one go (about 3–4 h on a Colab T4).

## 6. Demo

```bash
streamlit run app/streamlit_app.py
```

Pick a checkpoint, upload an image, see the top-3 classes, the cross-dataset matrix and the PACE map.

## Project layout

```
configs/      default.yaml (all settings), taxonomy.yaml (label harmonisation rules)
src/plankton/ taxonomy, indexing, data (transforms, loaders), models, engine (training), metrics, pace
scripts/      prepare_data, run_experiments, analyse_domain_shift, pace_context, make_figures, fill_documents
app/          Streamlit demo
notebooks/    Colab notebook that runs everything
tests/        unit tests
```


"""Cross-dataset plankton classification dashboard."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
import torch
from PIL import Image

from plankton.data import build_transforms
from plankton.models import build_model
from plankton.taxonomy import Taxonomy
from plankton.utils import load_config


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Plankton Classification Dashboard",
    layout="wide"
)

cfg = load_config(ROOT / "configs" / "fast.yaml")
tax = Taxonomy.load(ROOT / "configs" / "taxonomy.yaml")

res = ROOT / cfg["results_dir"]
index_dir = ROOT / cfg["index_dir"]

results_file = res / "results.csv"
summary_file = res / "summary.json"
pace_csv = res / "pace_chl_summary.csv"
pace_map = res / "figures" / "pace_chl_map.png"

ckpts = sorted((res / "checkpoints").glob("*.pt"))

st.title("Cross-Dataset Plankton Classification")
st.caption(
    "Deep learning, transfer learning, domain adaptation "
    "and NASA PACE environmental context"
)


# --------------------------------------------------
# MODEL LOADING
# --------------------------------------------------

if not ckpts:
    st.warning("No model checkpoints found.")
    st.stop()


@st.cache_resource
def load_model(ckpt_path):

    stem = Path(ckpt_path).stem
    exp = stem.split("_")[0]
    source = stem.split("_")[-1]

    backbone = stem[len(exp) + 1:-(len(source) + 1)]

    state = torch.load(ckpt_path, map_location="cpu")

    head_keys = [
        k for k in state
        if k.startswith("head") and k.endswith("weight")
    ]

    n_out = state[head_keys[-1]].shape[0]

    idx = pd.read_csv(index_dir / f"{source}.csv")

    classes = [
        c for c in tax.classes
        if c in set(idx.label)
    ]

    if len(classes) != n_out:
        raise ValueError(
            f"Checkpoint has {n_out} outputs, "
            f"but {len(classes)} classes were found."
        )

    model = build_model(
        backbone,
        n_out,
        pretrained=False
    )

    model.load_state_dict(state)
    model.eval()

    return model, classes, exp, backbone, source


# --------------------------------------------------
# IMAGE CLASSIFICATION
# --------------------------------------------------

st.header("1. Plankton Image Classification")

col1, col2 = st.columns([1, 2])

with col1:

    choice = st.selectbox(
        "Select trained model",
        [c.name for c in ckpts]
    )

    model, classes, exp, backbone, source = load_model(
        str(res / "checkpoints" / choice)
    )

    st.write(f"**Backbone:** {backbone}")
    st.write(f"**Training dataset:** {source}")
    st.write(f"**Experiment:** {exp}")

    uploaded = st.file_uploader(
        "Upload a plankton image",
        type=["png", "jpg", "jpeg", "tif", "tiff", "bmp"]
    )

with col2:

    if uploaded:

        img = Image.open(uploaded)

        if img.mode not in ("L", "RGB"):
            img = img.convert("RGB")

        x = build_transforms(
            cfg,
            train=False
        )(img).unsqueeze(0)

        with torch.no_grad():
            probabilities = torch.softmax(
                model(x), dim=1
            )[0].numpy()

        order = np.argsort(-probabilities)[:3]

        st.image(img, width=300)

        st.subheader(
            f"Prediction: {classes[order[0]]} "
            f"({100 * probabilities[order[0]]:.1f}%)"
        )

        st.bar_chart(
            pd.DataFrame(
                {"Probability": probabilities[order]},
                index=[classes[i] for i in order]
            )
        )


# --------------------------------------------------
# LOAD EXPERIMENT RESULTS
# --------------------------------------------------

if results_file.exists():

    df = pd.read_csv(results_file)

else:

    df = pd.DataFrame()

if not df.empty:

    for col in ["frac", "macro_f1"]:
        if col in df.columns:
            df[col] = pd.to_numeric(
                df[col], errors="coerce"
            )


# --------------------------------------------------
# EXPERIMENT COMPARISON E1 E2 E3
# --------------------------------------------------

st.divider()
st.header("2. Experiment Performance Comparison")

if not df.empty:

    required = {"exp", "frac", "macro_f1"}

    if required.issubset(df.columns):

        comparison = (
            df[
                (df["frac"] == 0) &
                (df["exp"].isin(["E1", "E2", "E3"]))
            ]
            .groupby("exp")["macro_f1"]
            .mean()
            .reindex(["E1", "E2", "E3"])
            .dropna()
        )

        if not comparison.empty:

            comparison.index = [
                {
                    "E1": "Scratch CNN",
                    "E2": "Linear Probing",
                    "E3": "Fine-Tuning"
                }[x]
                for x in comparison.index
            ]

            st.bar_chart(comparison)

            st.dataframe(
                comparison.rename(
                    "Mean Macro-F1"
                ).to_frame(),
                use_container_width=True
            )

        else:
            st.info("No E1-E3 comparison results available.")

    else:
        st.warning("Required experiment columns are missing.")

else:
    st.info("Experiment results CSV not found.")


# --------------------------------------------------
# FEW-SHOT LEARNING E4
# --------------------------------------------------

st.divider()
st.header("3. Few-Shot Domain Adaptation (E4)")

if not df.empty:

    if {"exp", "frac", "macro_f1"}.issubset(df.columns):

        fewshot = df[
            (df["exp"] == "E4") &
            (df["frac"].isin([0.05, 0.10, 0.20]))
        ]

        if not fewshot.empty:

            fewshot_summary = (
                fewshot.groupby("frac")["macro_f1"]
                .mean()
                .reindex([0.05, 0.10, 0.20])
                .dropna()
            )

            fewshot_summary.index = [
                "5% labelled data",
                "10% labelled data",
                "20% labelled data"
            ]

            st.bar_chart(fewshot_summary)

            st.dataframe(
                fewshot_summary.rename(
                    "Mean Macro-F1"
                ).to_frame(),
                use_container_width=True
            )

        else:
            st.info("No E4 few-shot results available.")


# --------------------------------------------------
# CROSS-DATASET RESULTS
# --------------------------------------------------

st.divider()
st.header("4. Cross-Dataset Performance")

if not df.empty:

    required = {
        "backbone", "exp", "frac",
        "source", "target", "macro_f1"
    }

    if required.issubset(df.columns):

        selected = df[
            (df["backbone"] == backbone) &
            (df["exp"] == exp) &
            (df["frac"] == 0)
        ]

        if not selected.empty:

            matrix = selected.pivot_table(
                index="source",
                columns="target",
                values="macro_f1",
                aggfunc="mean"
            )

            st.dataframe(
                matrix.round(3),
                use_container_width=True
            )

        else:
            st.info("No matching cross-dataset results.")


# --------------------------------------------------
# MODEL EVALUATION: CONFUSION MATRIX AND CLASS METRICS
# --------------------------------------------------

st.divider()
st.header("5. Detailed Model Evaluation")

if not df.empty and {"exp", "backbone", "frac", "source", "target"}.issubset(df.columns):

    evaluation_rows = df[
        (df["exp"] == exp) &
        (df["backbone"] == backbone)
    ].copy()

    if exp != "E4":
        evaluation_rows = evaluation_rows[evaluation_rows["frac"] == 0]

    if not evaluation_rows.empty:

        evaluation_rows["evaluation"] = (
            evaluation_rows["source"].str.upper()
            + " → "
            + evaluation_rows["target"].str.upper()
            + " | "
            + evaluation_rows["frac"].astype(str)
        )

        selected_eval = st.selectbox(
            "Select evaluation",
            evaluation_rows["evaluation"].tolist()
        )

        row = evaluation_rows[
            evaluation_rows["evaluation"] == selected_eval
        ].iloc[0]

        c1, c2, c3 = st.columns(3)

        c1.metric("Macro-F1", f"{row['macro_f1']:.3f}")
        c2.metric("Accuracy", f"{row['accuracy']:.3f}")
        c3.metric("Test images", int(row["n_test"]))

        # Per-class recall
        st.subheader("Per-Class Recall")

        recall_data = json.loads(row["per_class_recall"])

        recall_df = pd.DataFrame(
            {"Recall": recall_data}
        )

        st.bar_chart(recall_df)
        
        # Per-class precision and F1-score
        confusion = np.array(json.loads(row["confusion"]))

        true_positive = np.diag(confusion)
        predicted_count = confusion.sum(axis=0)
        actual_count = confusion.sum(axis=1)

        precision = np.divide(
            true_positive,
            predicted_count,
            out=np.zeros_like(true_positive, dtype=float),
            where=predicted_count != 0
        )

        recall = np.divide(
            true_positive,
            actual_count,
            out=np.zeros_like(true_positive, dtype=float),
            where=actual_count != 0
        )

        f1 = np.divide(
            2 * precision * recall,
            precision + recall,
            out=np.zeros_like(precision),
            where=(precision + recall) != 0
        )
        class_names = row["shared"].split("|")
        class_metrics = pd.DataFrame({
            "Class": class_names,
            "Precision": precision.round(3),
            "Recall": recall.round(3),
            "F1-Score": f1.round(3)
        })

        st.subheader("Detailed Per-Class Metrics")
        st.dataframe(class_metrics, use_container_width=True)
        # Confusion matrix heatmap
        fig, ax = plt.subplots(figsize=(8, 6))

        im = ax.imshow(confusion, cmap="Blues")

        ax.set_xticks(range(len(class_names)))
        ax.set_yticks(range(len(class_names)))

        ax.set_xticklabels(class_names, rotation=45, ha="right")
        ax.set_yticklabels(class_names)

        ax.set_xlabel("Predicted Class")
        ax.set_ylabel("Actual Class")
        ax.set_title("Confusion Matrix Heatmap")

        for i in range(len(class_names)):
            for j in range(len(class_names)):
                ax.text(
                j, i, int(confusion[i][j]),
                    ha="center", va="center"
                )

        fig.colorbar(im, ax=ax)
        fig.tight_layout()

        st.pyplot(fig)
        plt.close(fig)
        # Confusion matrix
        st.subheader("Confusion Matrix")

        confusion = json.loads(row["confusion"])
        class_names = row["shared"].split("|")

        confusion_df = pd.DataFrame(
            confusion,
            index=class_names,
            columns=class_names
        )

        st.caption(
            "Rows represent actual classes; columns represent predicted classes."
        )

        st.dataframe(
            confusion_df,
            use_container_width=True
        )

    else:
        st.info("No evaluation results for this model.")

else:
    st.info("Evaluation data is unavailable.")

# --------------------------------------------------
# DATASET OVERVIEW
# --------------------------------------------------

st.divider()
st.header("5. Dataset Overview")

dataset_info = []

for name in ["whoi", "zoolake", "ndsb", "zooscan"]:

    csv_path = index_dir / f"{name}.csv"

    if csv_path.exists():

        data = pd.read_csv(csv_path)

        dataset_info.append({
            "Dataset": name.upper(),
            "Images": len(data),
            "Classes": data["label"].nunique(),
            "Instrument": cfg["datasets"].get(
                name, {}
            ).get("instrument", "Unknown")
        })

if dataset_info:

    dataset_df = pd.DataFrame(dataset_info)

    st.dataframe(
        dataset_df,
        use_container_width=True
    )

    c1, c2 = st.columns(2)

    c1.metric(
        "Total indexed images",
        f"{dataset_df['Images'].sum():,}"
    )

    c2.metric(
        "Available datasets",
        len(dataset_df)
    )


# --------------------------------------------------
# DOMAIN SHIFT ANALYSIS
# --------------------------------------------------

st.divider()
st.header("6. Domain Shift Analysis")

domain_file = res / "domain_shift.csv"

if domain_file.exists():

    domain_df = pd.read_csv(domain_file)

    st.dataframe(
        domain_df,
        use_container_width=True
    )

    st.caption(
        "MMD² and Proxy A-distance quantify differences "
        "between dataset feature distributions."
    )

else:
    st.info("Domain shift analysis is not available.")


# --------------------------------------------------
# PACE SATELLITE CONTEXT
# --------------------------------------------------

st.divider()
st.header("7. NASA PACE Satellite Environmental Context")

if pace_csv.exists():

    pace_df = pd.read_csv(pace_csv)

    valid = pace_df.dropna(
        subset=["mean"]
    )

    if not valid.empty:

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Granules processed",
            len(valid)
        )

        c2.metric(
            "Average chlorophyll-a",
            f"{valid['mean'].mean():.3f} mg/m³"
        )

        c3.metric(
            "Valid satellite pixels",
            f"{int(valid['n_pixels'].sum()):,}"
        )

    st.subheader("Granule-wise chlorophyll-a statistics")

    st.dataframe(
        pace_df,
        use_container_width=True
    )

else:
    st.info("PACE satellite statistics are unavailable.")

if pace_map.exists():

    st.subheader("PACE Chlorophyll-a Distribution Map")

    st.image(
        str(pace_map),
        use_container_width=True
    )

st.caption(
    "Source: NASA PACE OCI Level-2 BGC. "
    "Chlorophyll-a provides regional environmental context, "
    "not individual plankton identification."
)


# --------------------------------------------------
# GENERATED FIGURES
# --------------------------------------------------

st.divider()
st.header("8. Research Visualizations")

figures_dir = res / "figures"

if figures_dir.exists():

    for figure in sorted(figures_dir.glob("*.png")):

        if figure.name == "pace_chl_map.png":
            continue

        st.subheader(figure.stem.replace("_", " ").title())

        st.image(
            str(figure),
            use_container_width=True
        )

else:
    st.info("No generated figures found.")


# --------------------------------------------------
# SUMMARY
# --------------------------------------------------

if summary_file.exists():

    st.divider()
    st.header("9. Experiment Summary")

    with st.expander("View summary numbers"):

        with open(summary_file, encoding="utf-8") as f:
            st.json(json.load(f))

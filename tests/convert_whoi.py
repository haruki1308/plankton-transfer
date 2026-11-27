
from datasets import load_dataset
from pathlib import Path

OUTPUT = Path(r"D:\plankton-data\whoi-images")
ds = load_dataset("nf-whoi/whoi-plankton-small")

labels = ds["train"].features["label"].names

print("Classes:", len(labels))

for split in ds:
    print("Converting:", split)

    for i, item in enumerate(ds[split]):
        label = labels[item["label"]]
        folder = OUTPUT / split / label
        folder.mkdir(parents=True, exist_ok=True)

        image = item["image"].convert("RGB")
        image.save(folder / f"{i:06d}.png")

    print("Finished:", split)

print("WHOI conversion complete!")

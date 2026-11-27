
from datasets import load_dataset
from pathlib import Path
from collections import defaultdict
import random
import sys

# Use the actual taxonomy rules from your project
sys.path.insert(0, "src")
from plankton.taxonomy import Taxonomy

DATASET = "nf-whoi/whoi-plankton-small"
OUTPUT = Path(r"D:\plankton-data\whoi-raw")
MAX_PER_CLASS = 800
SEED = 42

random.seed(SEED)

print("Loading cached WHOI dataset...")
ds = load_dataset(DATASET)

taxonomy = Taxonomy.load("configs/taxonomy.yaml")
labels = ds["train"].features["label"].names

# Collect eligible image indices across all official splits
candidates = defaultdict(list)

for split in ds:
    for i, item in enumerate(ds[split]):
        raw_label = labels[item["label"]]
        mapped = taxonomy.map(raw_label, "whoi")

        if mapped is not None:
            candidates[mapped].append((split, i, raw_label))

print("\nEligible harmonised classes:")
for group, items in sorted(candidates.items()):
    print(group, len(items))

# Select at most 800 images per harmonised class
selected = defaultdict(list)

for group, items in candidates.items():
    random.shuffle(items)
    selected[group] = items[:MAX_PER_CLASS]

# Save images using their ORIGINAL WHOI class names
saved = 0

for group, items in selected.items():
    print(f"\nSaving {group}: {len(items)} images")

    for split, i, raw_label in items:
        image = ds[split][i]["image"]
        folder = OUTPUT / raw_label
        folder.mkdir(parents=True, exist_ok=True)

        image.save(folder / f"{split}_{i:06d}.png")
        saved += 1

print("\nWHOI preparation complete!")
print("Total images saved:", saved)
print("Output:", OUTPUT)


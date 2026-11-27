
from datasets import load_dataset

ds = load_dataset("nf-whoi/whoi-plankton-small")

labels = ds["train"].features["label"].names

print("Total classes:", len(labels))
print("\nWHOI class names:")

for i, name in enumerate(labels):
    print(i, name)


from datasets import load_dataset

print("Downloading WHOI Plankton Small...")

ds = load_dataset("nf-whoi/whoi-plankton-small")

print("\nDownload complete!")
print(ds)

for split in ds:
    print(split, len(ds[split]))

print("\nSample:")
print(ds["train"][0])

import sys
sys.path.insert(0, "src")

from data import make_loaders
from config import CLASS_NAMES

train_loader, val_loader, test_loader = make_loaders()

loaders = {
    "Train": train_loader,
    "Validation": val_loader,
    "Test": test_loader,
}

for name, loader in loaders.items():
    dataset = loader.dataset

    print(f"\n{name}:")
    print("Images:", len(dataset))

    print("Class distribution:")
    counts = dataset.df["label_id"].value_counts().sort_index()

    for label_id, count in counts.items():
        print(f"  {CLASS_NAMES[int(label_id)]}: {count}")

    images, labels, ids = next(iter(loader))

    print("Batch image shape:", tuple(images.shape))
    print("Batch labels shape:", tuple(labels.shape))
    print("First image ID:", ids[0])

print("\nData loading test completed successfully!")

"""Train a compact ArASL image classifier from Hugging Face.

- 70/15/15 split (train / validation / test). The test split is never used for
  choosing the model, so its accuracy is an honest estimate.
- Light augmentation (rotation, shift, brightness/contrast) on the training split
  only, to cope with different lighting and hand angles.
- Keeps the epoch with the best validation accuracy, then reports test accuracy
  and the weakest classes. Saves models/arasl_cnn.pt and models/labels.json.
"""
import argparse
import json
from collections import Counter

import torch
from datasets import load_dataset
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from app.labels import labels_from_dataset
from app.model import MODEL_PATH, PREPROCESS, ArASLCNN

AUGMENT = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.RandomAffine(degrees=12, translate=(0.08, 0.08), scale=(0.9, 1.1)),
    transforms.ColorJitter(brightness=0.35, contrast=0.35),
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,)),
])


class HFDataset(Dataset):
    def __init__(self, dataset, image_key, indices, transform):
        self.dataset, self.image_key, self.indices, self.transform = dataset, image_key, indices, transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        row = self.dataset[int(self.indices[i])]
        return self.transform(row[self.image_key].convert("RGB")), int(row["label"])


def evaluate(model, loader, device, num_classes):
    model.eval()
    correct = total = 0
    per_class_ok, per_class_n = Counter(), Counter()
    with torch.inference_mode():
        for x, y in loader:
            pred = model(x.to(device)).argmax(1).cpu()
            correct += (pred == y).sum().item()
            total += len(y)
            for t, p in zip(y.tolist(), pred.tolist()):
                per_class_n[t] += 1
                per_class_ok[t] += int(t == p)
    per_class = {c: per_class_ok[c] / per_class_n[c] for c in range(num_classes) if per_class_n[c]}
    return correct / max(1, total), per_class


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--limit", type=int, default=0, help="Optional small subset for a quick smoke run")
    parser.add_argument("--no-augment", action="store_true")
    args = parser.parse_args()

    ds = load_dataset("pain/ArASL_Database_Grayscale", split="train")
    image_key = "image" if "image" in ds.column_names else "img"
    letters = labels_from_dataset(ds)

    order = torch.randperm(len(ds), generator=torch.Generator().manual_seed(42)).tolist()
    if args.limit:
        order = order[: min(args.limit, len(order))]
    n_val = n_test = max(1, int(len(order) * 0.15))
    test_idx, val_idx, train_idx = order[:n_test], order[n_test:n_test + n_val], order[n_test + n_val:]

    train_tf = PREPROCESS if args.no_augment else AUGMENT
    loaders = {
        "train": DataLoader(HFDataset(ds, image_key, train_idx, train_tf), batch_size=args.batch_size, shuffle=True),
        "val": DataLoader(HFDataset(ds, image_key, val_idx, PREPROCESS), batch_size=args.batch_size),
        "test": DataLoader(HFDataset(ds, image_key, test_idx, PREPROCESS), batch_size=args.batch_size),
    }
    print(f"train={len(train_idx)} val={len(val_idx)} test={len(test_idx)} augment={not args.no_augment}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ArASLCNN(num_classes=len(letters)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))
    criterion = nn.CrossEntropyLoss()

    best_val, best_state = -1.0, None
    for epoch in range(args.epochs):
        model.train()
        loss_sum = total = correct = 0
        for x, y in loaders["train"]:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(y)
            total += len(y)
            correct += (logits.argmax(1) == y).sum().item()
        scheduler.step()
        val_acc, _ = evaluate(model, loaders["val"], device, len(letters))
        mark = ""
        if val_acc > best_val:
            best_val, best_state, mark = val_acc, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, "  ← best"
        print(f"Epoch {epoch + 1}/{args.epochs} | loss={loss_sum / total:.4f} | train_acc={correct / total:.3f} | val_acc={val_acc:.3f}{mark}")

    model.load_state_dict(best_state)
    test_acc, per_class = evaluate(model, loaders["test"], device, len(letters))
    print(f"\nTest accuracy (images never used in training or model selection): {test_acc:.3f}")
    weakest = sorted(per_class.items(), key=lambda kv: kv[1])[:5]
    print("Weakest classes: " + ", ".join(f"{letters[c]} {acc:.0%}" for c, acc in weakest))

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, MODEL_PATH)
    (MODEL_PATH.parent / "labels.json").write_text(
        json.dumps({"labels": letters, "val_acc": best_val, "test_acc": test_acc}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Saved: {MODEL_PATH}")


if __name__ == "__main__":
    main()

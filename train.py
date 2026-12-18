import os
import json
import random
import csv
from pathlib import Path
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.models as models

from torchvision.models import MobileNet_V2_Weights
from torchvision import transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader, Subset

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report


# ============================================================
# 1. Configuration
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent

DEFAULT_DATA_DIR = (
    Path.home() / "Desktop" / "ML-Projects" / "dataset-resized"
)

# Can be overridden using the WASTE_DATA_DIR environment variable
DATA_DIR = Path(
    os.environ.get("WASTE_DATA_DIR", str(DEFAULT_DATA_DIR))
).expanduser()

OUTPUT_DIR = PROJECT_DIR / "results" / "training_runs"

SEED = 42

IMAGE_SIZE = 224
BATCH_SIZE = 32

NUM_EPOCHS = 50
LEARNING_RATE = 0.001

SIZE_INNER = 100
DROPOUT_RATE = 0.2

NUM_CLASSES = 6

CLASSES = [
    "cardboard",
    "glass",
    "metal",
    "paper",
    "plastic",
    "trash",
]


# ============================================================
# 2. Reproducibility
# ============================================================

def set_seed(seed=42):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ============================================================
# 3. Device
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# 4. Image Transformations
# ============================================================

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_transforms():

    return transforms.Compose([

        transforms.Resize(224),

        transforms.Pad(
            padding=(0, 37, 0, 38),
            fill=(255, 255, 255)
        ),

        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=IMAGENET_MEAN,
            std=IMAGENET_STD
        )

    ])


# ============================================================
# 5. Load Dataset and Split Data
# ============================================================

def prepare_data():

    if not DATA_DIR.exists():
        raise FileNotFoundError(
            f"Dataset directory not found: {DATA_DIR}\n"
            "Set the WASTE_DATA_DIR environment variable "
            "to your dataset location."
        )

    dataset = ImageFolder(
        root=DATA_DIR,
        transform=get_transforms()
    )

    print("\n========== DATASET ==========")
    print("Dataset:", DATA_DIR)
    print("Class mapping:", dataset.class_to_idx)
    print("Total images:", len(dataset))

    if dataset.classes != CLASSES:
        raise ValueError(
            f"Unexpected class order: {dataset.classes}\n"
            f"Expected: {CLASSES}"
        )

    indices = np.arange(len(dataset))
    labels = np.array(dataset.targets)

    # First split: 70% training, 30% temporary
    train_indices, temp_indices = train_test_split(
        indices,
        test_size=0.30,
        random_state=SEED,
        stratify=labels
    )

    # Second split: 15% validation, 15% test
    val_indices, test_indices = train_test_split(
        temp_indices,
        test_size=0.50,
        random_state=SEED,
        stratify=labels[temp_indices]
    )

    print("\n========== DATA SPLIT ==========")
    print("Training:", len(train_indices))
    print("Validation:", len(val_indices))
    print("Test:", len(test_indices))

    # Calculate class weights using training data only
    train_labels = labels[train_indices]

    train_counts = np.bincount(
        train_labels,
        minlength=NUM_CLASSES
    )

    if np.any(train_counts == 0):
        raise ValueError("At least one class has no training samples.")

    num_samples = len(train_indices)

    class_weights = num_samples / (
        NUM_CLASSES * train_counts
    )

    class_weights = torch.tensor(
        class_weights,
        dtype=torch.float32
    ).to(device)

    print("\n========== CLASS WEIGHTS ==========")

    for class_name, class_idx in dataset.class_to_idx.items():

        print(
            f"{class_name:12} | "
            f"Count: {train_counts[class_idx]:4} | "
            f"Weight: {class_weights[class_idx].item():.6f}"
        )

    # Create subsets
    train_dataset = Subset(
        dataset,
        train_indices.tolist()
    )

    val_dataset = Subset(
        dataset,
        val_indices.tolist()
    )

    test_dataset = Subset(
        dataset,
        test_indices.tolist()
    )

    # Reproducible DataLoader shuffling
    generator = torch.Generator()
    generator.manual_seed(SEED)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
        generator=generator
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda")
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda")
    )

    return (
        train_loader,
        val_loader,
        test_loader,
        class_weights
    )


# ============================================================
# 6. Model Architecture
# ============================================================

class WasteClassifierMobileNet(nn.Module):

    def __init__(
        self,
        size_inner=100,
        droprate=0.2,
        num_classes=6
    ):

        super().__init__()

        # Load pretrained MobileNetV2
        self.base_model = models.mobilenet_v2(
            weights=MobileNet_V2_Weights.IMAGENET1K_V1
        )

        # Freeze pretrained feature extractor
        for param in self.base_model.parameters():
            param.requires_grad = False

        # Remove original classifier
        self.base_model.classifier = nn.Identity()

        # Custom classification head
        self.global_avg_pooling = nn.AdaptiveAvgPool2d((1, 1))

        self.inner = nn.Linear(
            1280,
            size_inner
        )

        self.relu = nn.ReLU()

        self.dropout = nn.Dropout(droprate)

        self.output_layer = nn.Linear(
            size_inner,
            num_classes
        )

    def forward(self, x):

        x = self.base_model.features(x)

        x = self.global_avg_pooling(x)

        x = torch.flatten(x, 1)

        x = self.inner(x)

        x = self.relu(x)

        x = self.dropout(x)

        x = self.output_layer(x)

        return x


# ============================================================
# 7. Training and Validation
# ============================================================

def train_and_evaluate(
    model,
    train_loader,
    val_loader,
    optimizer,
    train_criterion,
    val_criterion,
    epochs,
    checkpoint_path
):

    best_val_accuracy = -1.0

    history = []

    for epoch in range(epochs):

        # ---------------- Training ----------------

        model.train()

        # Keep the frozen pretrained backbone in evaluation mode
        model.base_model.eval()

        running_loss = 0.0
        correct = 0
        total = 0

        for inputs, labels in train_loader:

            inputs = inputs.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(inputs)

            loss = train_criterion(outputs, labels)

            loss.backward()

            optimizer.step()

            running_loss += loss.item() * inputs.size(0)

            predicted = outputs.argmax(dim=1)

            total += labels.size(0)

            correct += (predicted == labels).sum().item()

        train_loss = running_loss / total
        train_accuracy = correct / total

        # ---------------- Validation ----------------

        model.eval()

        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():

            for inputs, labels in val_loader:

                inputs = inputs.to(device)
                labels = labels.to(device)

                outputs = model(inputs)

                loss = val_criterion(outputs, labels)

                val_loss += loss.item() * inputs.size(0)

                predicted = outputs.argmax(dim=1)

                val_total += labels.size(0)

                val_correct += (
                    predicted == labels
                ).sum().item()

        val_loss /= val_total
        val_accuracy = val_correct / val_total

        # ---------------- Epoch Results ----------------

        print(f"\nEpoch {epoch + 1}/{epochs}")

        print(
            f"Train Loss: {train_loss:.4f}, "
            f"Train Acc: {train_accuracy:.4f}"
        )

        print(
            f"Val Loss: {val_loss:.4f}, "
            f"Val Acc: {val_accuracy:.4f}"
        )

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "val_loss": val_loss,
            "val_accuracy": val_accuracy
        })

        # Save the best checkpoint
        if val_accuracy > best_val_accuracy:

            best_val_accuracy = val_accuracy

            torch.save(
                model.state_dict(),
                checkpoint_path
            )

            print(f"Best checkpoint saved: {checkpoint_path}")

    return best_val_accuracy, history


# ============================================================
# 8. Test Evaluation
# ============================================================

def evaluate_test(model, test_loader, checkpoint_path):

    print("\n========== FINAL TEST EVALUATION ==========")

    state_dict = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(state_dict)

    model.eval()

    y_true = []
    y_pred = []

    with torch.no_grad():

        for inputs, labels in test_loader:

            inputs = inputs.to(device)

            outputs = model(inputs)

            predictions = outputs.argmax(dim=1)

            y_true.extend(labels.tolist())

            y_pred.extend(predictions.cpu().tolist())

    test_accuracy = accuracy_score(y_true, y_pred)

    print(f"\nTest Accuracy: {test_accuracy:.4f}")

    print("\nClassification Report:")

    print(
        classification_report(
            y_true,
            y_pred,
            labels=list(range(NUM_CLASSES)),
            target_names=CLASSES,
            digits=4,
            zero_division=0
        )
    )


# ============================================================
# 9. Main
# ============================================================

def main():

    set_seed(SEED)

    print("Device:", device)

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    print("\n========== PREPARING DATA ==========")

    (
        train_loader,
        val_loader,
        test_loader,
        class_weights
    ) = prepare_data()

    # Create a separate directory for each training run
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")

    run_dir = OUTPUT_DIR / f"run_{run_id}"
    run_dir.mkdir(parents=True, exist_ok=False)

    checkpoint_path = run_dir / "best_model.pth"

    # Initialize model
    model = WasteClassifierMobileNet(
        size_inner=SIZE_INNER,
        droprate=DROPOUT_RATE,
        num_classes=NUM_CLASSES
    ).to(device)

    # Optimize trainable parameters only
    optimizer = optim.Adam(
        filter(
            lambda p: p.requires_grad,
            model.parameters()
        ),
        lr=LEARNING_RATE
    )

    # Weighted training loss
    train_criterion = nn.CrossEntropyLoss(
        weight=class_weights
    )

    # Standard validation loss
    val_criterion = nn.CrossEntropyLoss()

    print("\n========== MODEL CONFIGURATION ==========")
    print("Architecture: MobileNetV2")
    print("Hidden Layer:", SIZE_INNER)
    print("Dropout:", DROPOUT_RATE)
    print("Learning Rate:", LEARNING_RATE)
    print("Batch Size:", BATCH_SIZE)
    print("Epochs:", NUM_EPOCHS)
    print("Loss: Weighted Cross Entropy")

    # Training
    best_accuracy, history = train_and_evaluate(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        train_criterion=train_criterion,
        val_criterion=val_criterion,
        epochs=NUM_EPOCHS,
        checkpoint_path=checkpoint_path
    )

    # Save training history
    history_path = run_dir / "training_history.csv"

    with history_path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "epoch",
                "train_loss",
                "train_accuracy",
                "val_loss",
                "val_accuracy"
            ]
        )

        writer.writeheader()
        writer.writerows(history)

    # Save configuration metadata
    metadata = {
        "architecture": "MobileNetV2",
        "pretrained_weights": "IMAGENET1K_V1",
        "frozen_backbone": True,
        "classes": CLASSES,
        "class_weights": class_weights.cpu().tolist(),
        "image_size": IMAGE_SIZE,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "hidden_layer": SIZE_INNER,
        "dropout": DROPOUT_RATE,
        "epochs": NUM_EPOCHS,
        "optimizer": "Adam",
        "loss": "Weighted Cross Entropy",
        "seed": SEED,
        "best_validation_accuracy": best_accuracy,
        "checkpoint": str(checkpoint_path.relative_to(PROJECT_DIR)),
        "dataset_path": str(DATA_DIR)
    }

    metadata_path = run_dir / "training_metadata.json"

    with metadata_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4)

    # Evaluate the selected best checkpoint on test data
    evaluate_test(
        model,
        test_loader,
        checkpoint_path
    )

    print("\n========== TRAINING COMPLETED ==========")
    print("Best Validation Accuracy:", best_accuracy)
    print("Output directory:", run_dir)


if __name__ == "__main__":
    main()

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from dataset import OCRDataset, collate_fn
from model import CRNN
from charset import num_classes, blank_idx
import os


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 8
EPOCHS = 20
LEARNING_RATE = 0.001

IMAGE_FOLDER = "dataset\\images"
EXCEL_PATH = "dataset\\labels.xlsx"

SAVE_PATH = "../saved_models/model.pth"


# =========================
# DATASET
# =========================

dataset = OCRDataset(
    image_folder=IMAGE_FOLDER,
    excel_path=EXCEL_PATH
)
print("Taille dataset :", len(dataset))

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    collate_fn=collate_fn
)


# =========================
# MODEL
# =========================

model = CRNN(num_classes=num_classes).to(DEVICE)

criterion = nn.CTCLoss(blank=blank_idx, zero_infinity=True)
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)


# =========================
# TRAINING LOOP
# =========================
print("Début entraînement...")

for epoch in range(EPOCHS):

    model.train()
    total_loss = 0
    print("Batch reçu")

    for images, labels, input_lengths, label_lengths in loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        # convertir en tensor
        input_lengths = torch.tensor(input_lengths, dtype=torch.long)
        label_lengths = torch.tensor(label_lengths, dtype=torch.long)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(
            outputs,
            labels,
            input_lengths,
            label_lengths
        )

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch [{epoch+1}/{EPOCHS}] Loss: {total_loss:.4f}")


# =========================
# SAVE MODEL
# =========================

os.makedirs("../saved_models", exist_ok=True)

torch.save(model.state_dict(), SAVE_PATH)

print("Modèle sauvegardé !")

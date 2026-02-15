import os
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms as transforms
from encode import encode_text,decode_output

class OCRDataset(Dataset):
    def __init__(self, image_folder, excel_path, img_height=64):
        self.image_folder = image_folder
        self.data = pd.read_excel(excel_path)

        self.img_height = img_height

        self.transform = transforms.Compose([
            transforms.Grayscale(),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.data)

    def resize_keep_ratio(self, img):
        w, h = img.size
        new_w = int(self.img_height * w / h)
        img = img.resize((new_w, self.img_height))
        return img

    def __getitem__(self, idx):

        row = self.data.iloc[idx]
        image_name = row["file_name"]
        text =str(row["text"])

        image_path = os.path.join(self.image_folder, image_name)

        img = Image.open(image_path).convert("RGB")
        img = self.resize_keep_ratio(img)
        img = self.transform(img)

        # normaliser 0-1 déjà fait par ToTensor()

        label = torch.tensor(encode_text(text), dtype=torch.long)

        return img, label


def collate_fn(batch):
    images, labels = zip(*batch)

    # largeur max
    max_width = max(img.shape[2] for img in images)

    padded_images = []
    input_lengths = []
    label_lengths = []

    for img in images:
        c, h, w = img.shape
        pad = torch.zeros((c, h, max_width - w))
        padded_img = torch.cat((img, pad), dim=2)
        padded_images.append(padded_img)
        input_lengths.append(max_width // 4)  # dépend du CNN

    for label in labels:
        label_lengths.append(len(label))

    padded_images = torch.stack(padded_images)
    labels = torch.cat(labels)

    return padded_images, labels, input_lengths, label_lengths


dataset=OCRDataset(
    image_folder='dataset\\images',
    excel_path="dataset\\labels.xlsx"
)
loader=DataLoader(
    dataset,
    batch_size=8,
    shuffle=True,
    collate_fn=collate_fn
)


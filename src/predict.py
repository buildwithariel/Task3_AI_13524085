"""Jalankan ensemble 5-fold Experiment II buat generate submission.csv dan prediksi RealWorldTest.

Cara pakai: pip install -r requirements.txt, taruh fold1.pt..fold5.pt di notebooks/fold_checkpoints/
(link download ada di README), lalu `python src/predict.py`.
"""
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "notebooks" / "data"
CHECKPOINT_DIR = ROOT / "notebooks" / "fold_checkpoints"
REALWORLD_DIR = ROOT / "RealWorldTest"

LABELS = ["deredere", "kuudere", "tsundere"]
LABEL2ID = {label: idx for idx, label in enumerate(LABELS)}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

IMAGE_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
eval_image_transform = T.Compose([
    T.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    T.ToTensor(),
    T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

TEXT_MODEL_NAME = "distilbert-base-uncased"
MAX_TOKEN_LENGTH = 320
tokenizer = AutoTokenizer.from_pretrained(TEXT_MODEL_NAME)


class DereDataset(Dataset):
    def __init__(self, dataframe, resolve_image_path, image_transform):
        self.dataframe = dataframe.reset_index(drop=True)
        self.resolve_image_path = resolve_image_path
        self.image_transform = image_transform

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, index):
        row = self.dataframe.iloc[index]
        image = Image.open(self.resolve_image_path(row["file_name"])).convert("RGB")
        text_encoding = tokenizer(
            row["personality"],
            max_length=MAX_TOKEN_LENGTH,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "image": self.image_transform(image),
            "input_ids": text_encoding["input_ids"].squeeze(0),
            "attention_mask": text_encoding["attention_mask"].squeeze(0),
        }


class DereClassifier(nn.Module):
    def __init__(self, text_model_name=TEXT_MODEL_NAME, image_model_name="resnet18", num_classes=3, projection_dim=128):
        super().__init__()
        self.text_encoder = AutoModel.from_pretrained(text_model_name)
        self.image_encoder = timm.create_model(image_model_name, pretrained=True, num_classes=0)

        self.text_proj = nn.Linear(self.text_encoder.config.hidden_size, projection_dim)
        self.img_proj = nn.Linear(self.image_encoder.num_features, projection_dim)

        self.classifier = nn.Sequential(
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(projection_dim * 2, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, image, input_ids, attention_mask):
        text_pooled = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0, :]
        image_pooled = self.image_encoder(image)
        combined = torch.cat([self.text_proj(text_pooled), self.img_proj(image_pooled)], dim=1)
        return self.classifier(combined)


def load_fold_model(checkpoint_path):
    model = DereClassifier().to(device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()
    return model


@torch.no_grad()
def predict_probs(model, data_loader):
    all_probs = []
    for batch in data_loader:
        logits = model(batch["image"].to(device), batch["input_ids"].to(device), batch["attention_mask"].to(device))
        all_probs.append(torch.softmax(logits, dim=1).cpu().numpy())
    return np.concatenate(all_probs, axis=0)


def predict_csv(models, csv_path, image_dir, out_path):
    df = pd.read_csv(csv_path)
    loader = DataLoader(
        DereDataset(df, lambda fn: str(image_dir / fn), eval_image_transform),
        batch_size=16, shuffle=False, num_workers=0,
    )
    probs = np.mean([predict_probs(m, loader) for m in models], axis=0)
    pd.DataFrame({
        "character_id": df["character_id"],
        "label": [LABELS[p] for p in probs.argmax(axis=1)],
    }).to_csv(out_path, index=False)
    print(f"saved {out_path}")


def main():
    fold_paths = sorted(glob.glob(str(CHECKPOINT_DIR / "fold*.pt")))
    if len(fold_paths) != 5:
        sys.exit(
            f"checkpoint fold tidak lengkap di {CHECKPOINT_DIR} "
            f"(ketemu {len(fold_paths)}/5). Download dulu dari link Google Drive di README."
        )

    print(f"device: {device}")
    print(f"loading {len(fold_paths)} fold checkpoints...")
    models = [load_fold_model(p) for p in fold_paths]

    predict_csv(models, DATA_DIR / "test.csv", DATA_DIR / "test", ROOT / "notebooks" / "submission.csv")

    realworld_csv = REALWORLD_DIR / "test.csv"
    if realworld_csv.exists():
        predict_csv(models, realworld_csv, REALWORLD_DIR / "test", REALWORLD_DIR / "real-word-predictions.csv")


if __name__ == "__main__":
    main()

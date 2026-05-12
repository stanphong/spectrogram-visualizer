import os
import glob
import urllib.request
import zipfile

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import ASTFeatureExtractor
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
import torchaudio

# ── 1. Download & extract RAVDESS ─────────────────────────────────────────────

RAVDESS_URL = "https://zenodo.org/record/1188976/files/Audio_Speech_Actors_01-24.zip"
RAVDESS_DIR = "ravdess/"

if not os.path.exists(RAVDESS_DIR):
    print("Downloading RAVDESS...")
    urllib.request.urlretrieve(RAVDESS_URL, "ravdess.zip")
    with zipfile.ZipFile("ravdess.zip", "r") as z:
        z.extractall(RAVDESS_DIR)
    print("Done.")
else:
    print("RAVDESS already downloaded, skipping.")

# ── 2. Parse files and encode labels ─────────────────────────────────────────

EMOTION_MAP = {
    "01": "neutral",  "02": "calm",
    "03": "happy",    "04": "sad",
    "05": "angry",    "06": "fearful",
    "07": "disgust",  "08": "surprised"
}

def parse_ravdess(root=RAVDESS_DIR):
    files, labels = [], []
    for wav in glob.glob(f"{root}**/*.wav", recursive=True):
        parts = os.path.basename(wav).split("-")
        emotion_code = parts[2]
        labels.append(EMOTION_MAP[emotion_code])
        files.append(wav)
    return files, labels

files, labels = parse_ravdess()
le = LabelEncoder()
y = le.fit_transform(labels)

print(f"Total files: {len(files)}")
print(f"Emotions: {le.classes_}")

# ── 3. PyTorch Dataset & DataLoaders ─────────────────────────────────────────

extractor = ASTFeatureExtractor.from_pretrained(
    "MIT/ast-finetuned-audioset-10-10-0.4593"
)

class RAVDESSDataset(Dataset):
    def __init__(self, files, labels):
        self.files = files
        self.labels = labels

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        wav, sr = torchaudio.load(self.files[idx])
        if sr != 16000:
            wav = torchaudio.functional.resample(wav, sr, 16000)
        wav = wav.mean(dim=0)
        inputs = extractor(
            wav.numpy(),
            sampling_rate=16000,
            return_tensors="pt"
        )
        return {
            "input_values": inputs["input_values"].squeeze(0),
            "label": torch.tensor(self.labels[idx], dtype=torch.long)
        }

X_train, X_val, y_train, y_val = train_test_split(
    files, y, test_size=0.2, random_state=42, stratify=y
)

train_ds = RAVDESSDataset(X_train, y_train)
val_ds   = RAVDESSDataset(X_val,   y_val)
train_dl = DataLoader(train_ds, batch_size=8, shuffle=True)
val_dl   = DataLoader(val_ds,   batch_size=8)

print(f"Train batches: {len(train_dl)} | Val batches: {len(val_dl)}")

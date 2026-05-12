import torch
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import numpy as np
from modelAST import model, device
from pipeline import val_dl, le
from train import train_accs, val_accs

model.eval()
all_preds, all_labels = [], []

with torch.no_grad():
    for batch in val_dl:
        x = batch["input_values"].to(device)
        logits = model(x).logits
        preds  = logits.argmax(1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(batch["label"].numpy())

cm = confusion_matrix(all_labels, all_preds)
class_names = le.classes_

plt.figure(figsize=(9, 7))
sns.heatmap(
    cm, annot=True, fmt="d", cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names
)

plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Emotion classifier — confusion matrix")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)
print("Saved confusion_matrix.png")

plt.figure(figsize=(8, 4))
plt.plot(train_accs, label="train")
plt.plot(val_accs,   label="val")
plt.xlabel("Epoch"); plt.ylabel("Accuracy")
plt.legend(); plt.tight_layout()
plt.savefig("learning_curves.png", dpi=150)
import torch
from transformers import ASTForAudioClassification
from pipeline import le, train_dl, val_dl

device = "cuda" if torch.cuda.is_available() else "cpu"

model = ASTForAudioClassification.from_pretrained(
    "MIT/ast-finetuned-audioset-10-10-0.4593",
    num_labels=len(le.classes_),
    ignore_mismatched_sizes=True  # replaces the 527-class head
)
model = model.to(device)

# Freeze the transformer backbone, only train the new head
for name, param in model.named_parameters():
    if "classifier" not in name:
        param.requires_grad = False

trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total     = sum(p.numel() for p in model.parameters())
print(f"Training {trainable:,} / {total:,} params")
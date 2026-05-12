import torch
from torch.optim import AdamW
import torch.nn.functional as F
from modelAST import model, device
from pipeline import train_dl, val_dl

optimizer = AdamW(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=1e-3
)

train_accs, val_accs = [], []

for epoch in range(10):
    # --- training ---
    model.train()
    correct = total = 0
    for batch in train_dl:
        x = batch["input_values"].to(device)
        y = batch["label"].to(device)
        logits = model(x).logits
        loss   = F.cross_entropy(logits, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        correct += (logits.argmax(1) == y).sum().item()
        total   += len(y)
    train_acc = correct / total

    # --- validation ---
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for batch in val_dl:
            x = batch["input_values"].to(device)
            y = batch["label"].to(device)
            logits = model(x).logits
            correct += (logits.argmax(1) == y).sum().item()
            total   += len(y)
    val_acc = correct / total

    train_accs.append(train_acc)
    val_accs.append(val_acc)
    print(f"Epoch {epoch+1:2d} | train {train_acc:.3f} | val {val_acc:.3f}")

torch.save(model.state_dict(), "emotion_ast.pt")
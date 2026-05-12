# Spectrogram Visualizer & Audio Emotion Classifier

Two audio ML projects built with Python:

1. **Spectrogram Visualizer** — compare mel spectrograms at different resolutions
2. **Zero-Shot Audio Classifier** — classify sounds using plain English labels (no training needed)
3. **Emotion Classifier** — fine-tuned Audio Spectrogram Transformer (AST) that detects emotion from speech

---

## Project Structure

```
Spectrogram_visualizer/
├── spc_vis.py                    # Mel spectrogram comparison (64 / 128 / 256 bins)
├── zshot_audio_classifier.py     # Zero-shot classifier using LAION-CLAP
└── emotion-classifier/
    ├── pipeline.py               # Downloads RAVDESS, parses labels, builds DataLoaders
    ├── modelAST.py               # Loads pretrained AST, replaces head for 8 emotions
    ├── train.py                  # Training loop, saves emotion_ast.pt
    └── visualize.py              # Confusion matrix + learning curves
```

---

## Setup

```bash
pip install librosa matplotlib numpy torch torchvision torchaudio \
            transformers laion-clap scikit-learn seaborn
```

---

## Usage

### 1. Spectrogram Visualizer
Edit `spc_vis.py` to point to your audio file, then:
```bash
python3 spc_vis.py
# outputs spectrograms.png
```

### 2. Zero-Shot Audio Classifier
Edit the `labels` list in `zshot_audio_classifier.py` and set your audio file, then:
```bash
python3 zshot_audio_classifier.py
# prints: Predicted: <label>
```

### 3. Emotion Classifier

Run in order:
```bash
python3 train.py       # downloads RAVDESS, trains model, saves emotion_ast.pt
python3 visualize.py   # generates confusion_matrix.png + learning_curves.png
```

The model fine-tunes only the classification head of `MIT/ast-finetuned-audioset-10-10-0.4593` on 8 RAVDESS emotions:
`neutral`, `calm`, `happy`, `sad`, `angry`, `fearful`, `disgust`, `surprised`

---

## Notes

- RAVDESS dataset is downloaded automatically on first run (~600MB)
- Trained model weights (`emotion_ast.pt`) are not included — run `train.py` to generate them
- A GPU is recommended for training but not required

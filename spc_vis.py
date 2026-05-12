import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np

y, sr = librosa.load("BAK.wav")

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, n_mels in zip(axes, [64, 128, 256]):
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=n_mels)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    librosa.display.specshow(mel_db, ax=ax, sr=sr)
    ax.set_title(f"{n_mels} mel bins")

plt.tight_layout()
plt.savefig("spectrograms.png")
import laion_clap

model = laion_clap.CLAP_Module(enable_fusion=False)
model.load_ckpt()

labels = ["dog barking", "rain falling", "car engine", "people talking", "instrument playing"]
text_embeds = model.get_text_embedding(labels)
audio_embed = model.get_audio_embedding_from_filelist(["BAK.wav"])

scores = audio_embed @ text_embeds.T
predicted = labels[scores.argmax()]
print(f"Predicted: {predicted}")
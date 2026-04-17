import whisper
import torch

filename = "audio.mp3"  # замени на свой файл

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", device)

model = whisper.load_model("medium").to(device)

result = model.transcribe(
    filename,
    language="ru",
    initial_prompt="разговор системных администраторов про серверы, SQL, MikroTik, VLAN, ERP",
    beam_size=5,
    best_of=5,
    temperature=0,
    fp16=torch.cuda.is_available()
)

print(result["text"])

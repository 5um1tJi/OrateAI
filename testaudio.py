
from src.speech.audio_analyzer import analyze_audio

audio_path = "untitled.wav"

with open(audio_path, "rb") as audio_file:
    audio_bytes = audio_file.read()

result = analyze_audio(audio_bytes)

print("\nAUDIO ANALYSIS")
print("--------------")

for metric, value in result.items():
    print(f"{metric}: {value}")


from src.graph.nodes import fluency_evaluator

with open("untitled.wav", "rb") as audio_file:
    audio_bytes = audio_file.read()

test_state = {
    "topic": "Artificial Intelligence",
    "transcript": """
    Um, I think artificial intelligence is useful.
    It, it helps people complete their work faster.
    You know, it can also save a lot of time.
    """,
    "audio_bytes": audio_bytes
}

result = fluency_evaluator(test_state)

print("\nFLUENCY EVALUATION")
print("------------------")

fluency = result.get("evaluation_results", {}).get("fluency")

if fluency:
    print("Score:", fluency["score"])
    print("Strengths:", fluency["strengths"])
    print("Issues:", fluency["issues"])
    print("Feedback:", fluency["feedback"])

    print("\nAUDIO METRICS:")
    for key, value in fluency["audio_metrics"].items():
        print(f"{key}: {value}")

else:
    print("Evaluation failed:")
    print(result.get("errors"))


from src.graph.nodes import articulation_evaluator

with open("untitled.wav", "rb") as audio_file:
    audio_bytes = audio_file.read()

test_state = {
    "topic": "Artificial Intelligence",
    "transcript": """
    Artificial intelligence helps people
    complete their work faster.
    """,
    "audio_bytes": audio_bytes
}

result = articulation_evaluator(test_state)

print("\nARTICULATION EVALUATION")
print("-----------------------")

articulation = result.get(
    "evaluation_results", {}
).get("articulation")

if articulation:
    print("Score:", articulation["score"])
    print("Strengths:", articulation["strengths"])
    print("Observations:", articulation["observations"])
    print("Feedback:", articulation["feedback"])
else:
    print("Evaluation failed:")
    print(result.get("errors"))

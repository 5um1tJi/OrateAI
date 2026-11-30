
from pathlib import Path

from src.graph.workflow import run_evaluation

# Replace this with the path to an actual recorded audio file.
AUDIO_PATH = Path("test_audio.wav")

if not AUDIO_PATH.exists():
    raise FileNotFoundError(
        f"Audio file not found: {AUDIO_PATH.resolve()}"
    )

with open(AUDIO_PATH, "rb") as audio_file:
    audio_bytes = audio_file.read()

initial_state = {
    "topic": "Unity And Diversity of reality",
    "transcript": """
    The world is a whole by its nature and yet, it is always taking on different appearances. 
    While people try hard to examine and explain one appearance, another one enters the stage and is contradictory to the previous one. 
    Scientists try to unite different manifestations of reality so that contradictions can be removed. However, 
    that is an extremely hard thing to do. There is only one single fact that is not subject to any doubt, a fact that is able to unite and reconcile 
    all branches of knowledge- the immense variety of forms through which our reality can appear to us. The diversity of variations is the foremost and fundamental quality of our world.
    """,
    "audio_bytes": audio_bytes,
    "audio_duration": 15.0
}

print("\nStarting complete LangGraph evaluation...")
print("=" * 60)

result = run_evaluation(initial_state)

print("\nFINAL EVALUATION")
print("=" * 60)

print("\nOverall Score:")
print(result.get("overall_score"))

print("\nOverall Feedback:")
print(result.get("overall_feedback"))

print("\nIndividual Evaluations:")
for name, evaluation in result.get("evaluation_results", {}).items():
    print(f"\n{name.upper()}")
    print("-" * 40)
    print(evaluation)

print("\nErrors:")
print(result.get("errors", []))

print("\nEvaluation completed.")


from src.graph.nodes import vocabulary_evaluator

test_state = {
    "topic": "Artificial Intelligence",
    "transcript": """
    I think artificial intelligence is very useful
    because it helps people to complete their work faster.
    """
}

result = vocabulary_evaluator(test_state)

print("\nVOCABULARY EVALUATION")
print("---------------------")

vocabulary = result.get("evaluation_results", {}).get("vocabulary")

if vocabulary:
    print("Score:", vocabulary["score"])
    print("Strengths:", vocabulary["strengths"])
    print("Suggestions:", vocabulary["suggestions"])
    print("Feedback:", vocabulary["feedback"])
else:
    print("Evaluation failed:")
    print(result.get("errors"))


from src.graph.nodes import sentence_structure_evaluator

test_state = {
    "transcript": """
    Technology is changing our lives.
    It helps people.
    It saves time.
    It makes work easier.
    I think this is very important.
    """
}

result = sentence_structure_evaluator(test_state)

print("\nSENTENCE STRUCTURE EVALUATION")
print("-----------------------------")

evaluation = result.get(
    "evaluation_results", {}
).get("sentence_structure")

if evaluation:
    print("Score:", evaluation["score"])
    print("Strengths:", evaluation["strengths"])
    print("Issues:", evaluation["issues"])
    print("Feedback:", evaluation["feedback"])
else:
    print("Evaluation failed:")
    print(result.get("errors"))

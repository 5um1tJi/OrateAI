
from src.graph.nodes import content_relevance_evaluator

test_state = {
    "topic": "Should artificial intelligence replace human teachers?",
    "transcript": """
    Artificial intelligence is becoming very popular.
    It can help students understand difficult subjects
    and provide personalized learning.

    However, I don't think AI should completely replace
    human teachers because teachers provide emotional
    support, motivation, and real human interaction.

    Therefore, AI should assist teachers rather than
    replace them.
    """
}

result = content_relevance_evaluator(test_state)

print("\nCONTENT RELEVANCE EVALUATION")
print("----------------------------")

evaluation = result.get(
    "evaluation_results", {}
).get("content_relevance")

if evaluation:
    print("Score:", evaluation["score"])
    print("Strengths:", evaluation["strengths"])
    print("Issues:", evaluation["issues"])
    print("Feedback:", evaluation["feedback"])
else:
    print("Evaluation failed:")
    print(result.get("errors"))


from langgraph.graph import StateGraph, START, END

from src.graph.state import EvaluationState

from src.graph.nodes import (
    audio_analysis_node,
    grammar_evaluator,
    vocabulary_evaluator,
    fluency_evaluator,
    articulation_evaluator,
    content_relevance_evaluator,
    sentence_structure_evaluator,
    aggregate_evaluations,
)


def build_evaluation_graph():

    builder = StateGraph(EvaluationState)

    # Register nodes
    builder.add_node("audio_analysis", audio_analysis_node)

    builder.add_node("grammar", grammar_evaluator)
    builder.add_node("vocabulary", vocabulary_evaluator)
    builder.add_node("fluency", fluency_evaluator)
    builder.add_node("articulation", articulation_evaluator)
    builder.add_node("content_relevance", content_relevance_evaluator)
    builder.add_node("sentence_structure", sentence_structure_evaluator)

    builder.add_node("aggregate", aggregate_evaluations)

    # Evaluators that only need transcript/topic
    text_evaluators = [
        "grammar",
        "vocabulary",
        "content_relevance",
        "sentence_structure",
    ]

    # Evaluators that need audio metrics
    audio_evaluators = [
        "fluency",
        "articulation",
    ]

    # Start text evaluation and audio analysis concurrently
    for node in text_evaluators:
        builder.add_edge(START, node)

    builder.add_edge(START, "audio_analysis")

    # Run audio-dependent evaluators after audio analysis
    for node in audio_evaluators:
        builder.add_edge("audio_analysis", node)

    # Wait for all six evaluators before aggregation
    all_evaluators = text_evaluators + audio_evaluators

    builder.add_edge(all_evaluators, "aggregate")
    builder.add_edge("aggregate", END)

    return builder.compile()


evaluation_graph = build_evaluation_graph()


def run_evaluation(initial_state: EvaluationState):
    return evaluation_graph.invoke(
        initial_state,
        config={
            "max_concurrency": 1
        }
    )

from typing import Annotated, Any, TypedDict
import operator


class EvaluationState(TypedDict, total=False):

    # ------------------------------------------
    # INPUT DATA
    # ------------------------------------------

    topic: str
    transcript: str
    audio_bytes: bytes
    audio_duration: float
    audio_metrics: dict[str, Any]

    # ------------------------------------------
    # INDIVIDUAL EVALUATION RESULTS
    # ------------------------------------------

    evaluation_results: Annotated[
        dict[str, Any],
        operator.or_
    ]

    # ------------------------------------------
    # FINAL EVALUATION
    # ------------------------------------------

    overall_score: float | None
    overall_feedback: str

    # ------------------------------------------
    # ERROR HANDLING
    # ------------------------------------------

    errors: Annotated[
        list[str],
        operator.add
    ]

    

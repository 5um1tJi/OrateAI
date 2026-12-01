
import json
import time
from langchain_core.prompts import ChatPromptTemplate
from src.speech.audio_analyzer import analyze_audio
from src.llm import get_llm
from src.graph.structured_output import invoke_with_strict_json_retry

GRAMMAR_SCHEMA = {
    "type": "object",
    "properties": {
        "score": {
            "type": "number"
        },
        "strengths": {
            "type": "array",
            "items": {"type": "string"}
        },
        "mistakes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "original": {"type": "string"},
                    "corrected": {"type": "string"},
                    "explanation": {"type": "string"}
                },
                "required": [
                    "original",
                    "corrected",
                    "explanation"
                ],
                "additionalProperties": False
            }
        },
        "feedback": {
            "type": "string"
        }
    },
    "required": [
        "score",
        "strengths",
        "mistakes",
        "feedback"
    ],
    "additionalProperties": False
}
def grammar_evaluator(state: dict) -> dict:

    transcript = state.get("transcript", "").strip()

    if not transcript:
        return {
            "errors": ["Grammar evaluation skipped: empty transcript."]
        }

    try:
        json_llm = get_llm().bind(
            temperature=0.2,
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "grammar_evaluation",
                    "strict": True,
                    "schema": GRAMMAR_SCHEMA
                }
            }
        )

        prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                """You are an expert English grammar evaluator.

Evaluate only:
- Subject-verb agreement
- Tenses
- Articles and prepositions
- Pronouns
- Singular/plural
- Sentence construction

Rules:
- Do not penalize informal but grammatically correct language.
- Do not invent grammatical mistakes.
- Identify only genuine errors.
- Give a score between 0 and 100.
- Keep explanations concise.
- Follow the JSON response schema provided by the API.
"""
            ),
            (
                "human",
                "Evaluate the grammar of this transcript:\n\n{transcript}"
            )
        ])

        chain = prompt | json_llm

        response = invoke_with_strict_json_retry(
                chain,
                {"transcript": transcript}
            )

        content = response.content

        if isinstance(content, list):
            content = "".join(
                item.get("text", "")
                if isinstance(item, dict)
                else str(item)
                for item in content
            )

        result = json.loads(content)

        score = float(result["score"])

        if not 0 <= score <= 100:
            raise ValueError("Score must be between 0 and 100.")

        if not isinstance(result["strengths"], list):
            raise ValueError("Strengths must be a list.")

        if not isinstance(result["mistakes"], list):
            raise ValueError("Mistakes must be a list.")

        if not isinstance(result["feedback"], str):
            raise ValueError("Feedback must be a string.")

        for mistake in result["mistakes"]:
            for field in ("original", "corrected", "explanation"):
                if not isinstance(mistake.get(field), str):
                    raise ValueError(
                        f"Invalid or missing mistake field: {field}"
                    )

        return {
            "evaluation_results": {
                "grammar": {
                    "score": score,
                    "strengths": result["strengths"],
                    "mistakes": result["mistakes"],
                    "feedback": result["feedback"]
                }
            }
        }

    except Exception as e:
        return {
            "errors": [
                f"Grammar evaluation failed: {str(e)}"
            ]
        }

VOCABULARY_SCHEMA = {
    "type": "object",
    "properties": {
        "score": {
            "type": "number"
        },
        "strengths": {
            "type": "array",
            "items": {"type": "string"}
        },
        "suggestions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "original": {"type": "string"},
                    "improved": {"type": "string"},
                    "explanation": {"type": "string"}
                },
                "required": [
                    "original",
                    "improved",
                    "explanation"
                ],
                "additionalProperties": False
            }
        },
        "feedback": {
            "type": "string"
        }
    },
    "required": [
        "score",
        "strengths",
        "suggestions",
        "feedback"
    ],
    "additionalProperties": False
}

def vocabulary_evaluator(state: dict) -> dict:

    transcript = state.get("transcript", "").strip()

    if not transcript:
        return {
            "errors": ["Vocabulary evaluation skipped: empty transcript."]
        }

    try:
        json_llm = get_llm().bind(
            temperature=0.2,
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "vocabulary_evaluation",
                    "strict": True,
                    "schema": VOCABULARY_SCHEMA
                }
            }
        )

        prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                """You are an expert English vocabulary evaluator.

Evaluate ONLY:
- Vocabulary range and variety
- Precision of word choices
- Appropriate use of words in context
- Repetitive or unnecessarily basic vocabulary
- Opportunities to use more natural and expressive words

Rules:
- Consider the speaker's topic and speaking context.
- Do not penalize simple vocabulary when it is appropriate.
- Do not suggest complicated words just to sound sophisticated.
- Do not invent vocabulary mistakes.
- Preserve the speaker's intended meaning.
- Give a score between 0 and 100.
- Keep explanations concise.

Return a valid JSON object containing exactly:
- score: number between 0 and 100
- strengths: list of strings
- suggestions: list of objects, each containing original, improved, explanation
- feedback: string

Return JSON only.
"""
            ),
            (
                "human",
                """Topic: {topic}

Evaluate the vocabulary used in this transcript:

{transcript}"""
            )
        ])

        chain = prompt | json_llm

        response = invoke_with_strict_json_retry(
            chain,
            {
                "topic": state.get("topic", "General conversation"),
                "transcript": transcript
            }
        )

        content = response.content

        if isinstance(content, list):
            content = "".join(
                item.get("text", "")
                if isinstance(item, dict)
                else str(item)
                for item in content
            )

        result = json.loads(content)

        score = float(result["score"])

        if not 0 <= score <= 100:
            raise ValueError("Vocabulary score must be between 0 and 100.")

        if not isinstance(result["strengths"], list):
            raise ValueError("Strengths must be a list.")

        if not isinstance(result["suggestions"], list):
            raise ValueError("Suggestions must be a list.")

        if not isinstance(result["feedback"], str):
            raise ValueError("Feedback must be a string.")

        for suggestion in result["suggestions"]:
            for field in ("original", "improved", "explanation"):
                if not isinstance(suggestion.get(field), str):
                    raise ValueError(
                        f"Invalid or missing suggestion field: {field}"
                    )

        return {
            "evaluation_results": {
                "vocabulary": {
                    "score": score,
                    "strengths": result["strengths"],
                    "suggestions": result["suggestions"],
                    "feedback": result["feedback"]
                }
            }
        }

    except Exception as e:
        return {
            "errors": [
                f"Vocabulary evaluation failed: {str(e)}"
            ]
        }

FLUENCY_SCHEMA = {
    "type": "object",
    "properties": {
        "score": {
            "type": "number"
        },
        "strengths": {
            "type": "array",
            "items": {"type": "string"}
        },
        "issues": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "example": {"type": "string"},
                    "explanation": {"type": "string"}
                },
                "required": ["example", "explanation"],
                "additionalProperties": False
            }
        },
        "feedback": {
            "type": "string"
        }
    },
    "required": [
        "score",
        "strengths",
        "issues",
        "feedback"
    ],
    "additionalProperties": False
}

def fluency_evaluator(state: dict) -> dict:

    transcript = state.get("transcript", "").strip()

    if not transcript:
        return {
            "errors": ["Fluency evaluation skipped: empty transcript."]
        }

    try:
        # Extract actual speech metrics from audio
        audio_metrics = state.get("audio_metrics", {})

        if not audio_metrics:
            return {
                "errors": ["Fluency evaluation skipped: audio metrics unavailable."]
            }

        json_llm = get_llm().bind(
            temperature=0.2,
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "fluency_evaluation",
                    "strict": True,
                    "schema": FLUENCY_SCHEMA
                }
            }
        )

        prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                """You are an expert English speaking fluency evaluator.

Evaluate fluency using BOTH the transcript and audio measurements.

Consider:
- Speaking rate and articulation rate
- Frequency and duration of pauses
- Unnecessary repetition
- Filler words such as um, uh, and you know
- Broken or incomplete sentences
- Natural flow and continuity

Rules:
- Use the audio measurements as evidence, not absolute rules.
- Do not assume faster speech always means better fluency.
- Do not penalize deliberate pauses or natural emphasis.
- Do not confuse grammar mistakes with fluency problems.
- Do not claim to measure pronunciation.
- Give a score between 0 and 100.
- Keep feedback concise and constructive.

Follow the JSON response schema provided by the API.
"""
            ),
            (
                "human",
                """Topic: {topic}

Speech transcript:
{transcript}

Audio measurements:
{audio_metrics}

Evaluate the speaker's fluency using all the information above."""
            )
        ])

        chain = prompt | json_llm

        response = invoke_with_strict_json_retry(
            chain,
            {
                "topic": state.get("topic", "General conversation"),
                "transcript": transcript,
                "audio_metrics": json.dumps(audio_metrics)
            }
        )

        content = response.content

        if isinstance(content, list):
            content = "".join(
                item.get("text", "")
                if isinstance(item, dict)
                else str(item)
                for item in content
            )

        result = json.loads(content)

        score = float(result["score"])

        if not 0 <= score <= 100:
            raise ValueError("Fluency score must be between 0 and 100.")

        strengths = result.get("strengths", [])
        issues = result.get("issues", [])
        feedback = result.get("feedback", "")

        if not isinstance(strengths, list):
            raise ValueError("Strengths must be a list.")

        if not isinstance(issues, list):
            raise ValueError("Issues must be a list.")

        if not isinstance(feedback, str):
            raise ValueError("Feedback must be a string.")

        for issue in issues:
            for field in ("example", "explanation"):
                if not isinstance(issue.get(field), str):
                    raise ValueError(
                        f"Invalid or missing issue field: {field}"
                    )

        return {
            "evaluation_results": {
                "fluency": {
                    "score": score,
                    "strengths": strengths,
                    "issues": issues,
                    "feedback": feedback,
                    "audio_metrics": audio_metrics
                }
            }
        }

    except Exception as e:
        return {
            "errors": [
                f"Fluency evaluation failed: {str(e)}"
            ]
        }

ARTICULATION_SCHEMA = {
    "type": "object",
    "properties": {
        "score": {"type": "number"},
        "strengths": {
            "type": "array",
            "items": {"type": "string"}
        },
        "observations": {
            "type": "array",
            "items": {"type": "string"}
        },
        "feedback": {"type": "string"}
    },
    "required": [
        "score",
        "strengths",
        "observations",
        "feedback"
    ],
    "additionalProperties": False
}

def articulation_evaluator(state: dict) -> dict:

    transcript = state.get("transcript", "").strip()

    if not transcript:
        return {
            "errors": ["Articulation evaluation skipped: empty transcript."]
        }


    try:
        audio_metrics = state.get("audio_metrics", {})

        if not audio_metrics:
            return {
                "errors": ["Articulation evaluation skipped: audio metrics unavailable."]
            }

        json_llm = get_llm().bind(
            temperature=0.2,
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "articulation_evaluation",
                    "strict": True,
                    "schema": ARTICULATION_SCHEMA
                }
            }
        )

        prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                """You are an expert speech articulation evaluator.

Evaluate the available evidence related to speech clarity.

Consider:
- Whisper's average log probability as an indirect recognition signal.
- Whisper's no-speech probability.
- Speech continuity and word-level timing.
- Whether the transcript contains signs of unclear or incomplete speech.

Rules:
- Do not claim Whisper metrics directly measure pronunciation accuracy.
- Do not assume a low recognition confidence means poor articulation.
- Background noise, microphone quality, accent and speaking style can affect recognition.
- Do not penalize a speaker's accent.
- Do not invent mispronounced words.
- If evidence is insufficient, explicitly mention this limitation.
- Give a cautious score between 0 and 100.
- Keep feedback concise and constructive.

Follow the JSON response schema provided by the API.
"""
            ),
            (
                "human",
                """Topic: {topic}

Transcript:
{transcript}

Audio measurements:
{audio_metrics}

Evaluate the available articulation evidence."""
            )
        ])

        chain = prompt | json_llm

        response = invoke_with_strict_json_retry(
            chain,
            {
                "topic": state.get("topic", "General conversation"),
                "transcript": transcript,
                "audio_metrics": json.dumps(audio_metrics)
            }
        )

        content = response.content

        if isinstance(content, list):
            content = "".join(
                item.get("text", "")
                if isinstance(item, dict)
                else str(item)
                for item in content
            )

        result = json.loads(content)

        score = float(result["score"])

        if not 0 <= score <= 100:
            raise ValueError("Articulation score must be between 0 and 100.")

        if not isinstance(result["strengths"], list):
            raise ValueError("Strengths must be a list.")

        if not isinstance(result["observations"], list):
            raise ValueError("Observations must be a list.")

        if not isinstance(result["feedback"], str):
            raise ValueError("Feedback must be a string.")

        return {
            "evaluation_results": {
                "articulation": {
                    "score": score,
                    "strengths": result["strengths"],
                    "observations": result["observations"],
                    "feedback": result["feedback"],
                    "audio_metrics": audio_metrics
                }
            }
        }

    except Exception as e:
        return {
            "errors": [
                f"Articulation evaluation failed: {str(e)}"
            ]
        }

CONTENT_RELEVANCE_SCHEMA = {
    "type": "object",
    "properties": {
        "score": {"type": "number"},
        "strengths": {
            "type": "array",
            "items": {"type": "string"}
        },
        "issues": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "example": {"type": "string"},
                    "explanation": {"type": "string"}
                },
                "required": ["example", "explanation"],
                "additionalProperties": False
            }
        },
        "feedback": {"type": "string"}
    },
    "required": ["score", "strengths", "issues", "feedback"],
    "additionalProperties": False
}

def content_relevance_evaluator(state: dict) -> dict:

    transcript = state.get("transcript", "").strip()
    topic = state.get("topic", "").strip()

    if not transcript:
        return {
            "errors": ["Content relevance evaluation skipped: empty transcript."]
        }

    if not topic:
        return {
            "errors": ["Content relevance evaluation skipped: topic is missing."]
        }

    try:
        json_llm = get_llm().bind(
            temperature=0.2,
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "content_relevance_evaluation",
                    "strict": True,
                    "schema": CONTENT_RELEVANCE_SCHEMA
                }
            }
        )

        prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                """You are an expert speech-content evaluator.

Evaluate how relevant and complete the speaker's response is to the assigned topic.

Consider:
- Relevance to the assigned topic
- Whether the main subject is properly addressed
- Quality and relevance of supporting explanations
- Use of relevant examples
- Unnecessary digressions or off-topic statements
- Completeness of the response

Rules:
- Evaluate the actual content, not grammar or vocabulary.
- Do not expect an exhaustive answer from a short speech.
- Consider the selected topic and likely speaking context.
- Do not penalize a speaker for expressing a different but relevant perspective.
- Do not invent missing information.
- Give a score between 0 and 100.
- Keep feedback constructive and concise.

Follow the JSON response schema provided by the API.
"""
            ),
            (
                "human",
                """Assigned topic:
{topic}

Speaker's transcript:
{transcript}

Evaluate the content relevance of this response."""
            )
        ])

        chain = prompt | json_llm

        response = invoke_with_strict_json_retry(
            chain,
            {
                "topic": topic,
                "transcript": transcript
            }
        )

        content = response.content

        if isinstance(content, list):
            content = "".join(
                item.get("text", "")
                if isinstance(item, dict)
                else str(item)
                for item in content
            )

        result = json.loads(content)

        score = float(result["score"])

        if not 0 <= score <= 100:
            raise ValueError(
                "Content relevance score must be between 0 and 100."
            )

        if not isinstance(result["strengths"], list):
            raise ValueError("Strengths must be a list.")

        if not isinstance(result["issues"], list):
            raise ValueError("Issues must be a list.")

        if not isinstance(result["feedback"], str):
            raise ValueError("Feedback must be a string.")

        for issue in result["issues"]:
            for field in ("example", "explanation"):
                if not isinstance(issue.get(field), str):
                    raise ValueError(
                        f"Invalid or missing issue field: {field}"
                    )

        return {
            "evaluation_results": {
                "content_relevance": {
                    "score": score,
                    "strengths": result["strengths"],
                    "issues": result["issues"],
                    "feedback": result["feedback"]
                }
            }
        }

    except Exception as e:
        return {
            "errors": [
                f"Content relevance evaluation failed: {str(e)}"
            ]
        }

SENTENCE_STRUCTURE_SCHEMA = {
    "type": "object",
    "properties": {
        "score": {"type": "number"},
        "strengths": {
            "type": "array",
            "items": {"type": "string"}
        },
        "issues": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "original": {"type": "string"},
                    "suggestion": {"type": "string"},
                    "explanation": {"type": "string"}
                },
                "required": ["original", "suggestion", "explanation"],
                "additionalProperties": False
            }
        },
        "feedback": {"type": "string"}
    },
    "required": ["score", "strengths", "issues", "feedback"],
    "additionalProperties": False
}

def sentence_structure_evaluator(state: dict) -> dict:

    transcript = state.get("transcript", "").strip()

    if not transcript:
        return {
            "errors": ["Sentence structure evaluation skipped: empty transcript."]
        }

    try:
        json_llm = get_llm().bind(
            temperature=0.2,
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "sentence_structure_evaluation",
                    "strict": True,
                    "schema": SENTENCE_STRUCTURE_SCHEMA
                }
            }
        )

        prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                """You are an expert English sentence structure evaluator.

Evaluate ONLY:
- Variety of sentence structures
- Logical arrangement of words and ideas
- Sentence completeness
- Use of connecting words and transitions
- Repetitive sentence patterns
- Clarity and readability of sentence construction

Rules:
- Do not confuse grammar mistakes with structural weaknesses.
- Do not penalize simple sentences when they are effective.
- Do not demand complex sentences unnecessarily.
- Consider the natural style of spoken English.
- Identify genuine structural weaknesses only.
- Give a score between 0 and 100.
- Keep explanations concise and constructive.

Follow the JSON response schema provided by the API.
"""
            ),
            (
                "human",
                """Evaluate the sentence structure of this speech:

{transcript}"""
            )
        ])

        chain = prompt | json_llm

        response = invoke_with_strict_json_retry(
            chain,
            {"transcript": transcript}
        )

        content = response.content

        if isinstance(content, list):
            content = "".join(
                item.get("text", "")
                if isinstance(item, dict)
                else str(item)
                for item in content
            )

        result = json.loads(content)

        score = float(result["score"])
        strengths = result.get("strengths", [])
        issues = result.get("issues", [])
        feedback = result.get("feedback", "")

        if not 0 <= score <= 100:
            raise ValueError("Sentence structure score must be between 0 and 100.")

        if not isinstance(strengths, list):
            raise ValueError("Strengths must be a list.")

        if not isinstance(issues, list):
            raise ValueError("Issues must be a list.")

        if not isinstance(feedback, str):
            raise ValueError("Feedback must be a string.")

        for issue in issues:
            for field in ("original", "suggestion", "explanation"):
                if not isinstance(issue.get(field), str):
                    raise ValueError(
                        f"Invalid or missing issue field: {field}"
                    )

        return {
            "evaluation_results": {
                "sentence_structure": {
                    "score": score,
                    "strengths": strengths,
                    "issues": issues,
                    "feedback": feedback
                }
            }
        }

    except Exception as e:
        return {
            "errors": [
                f"Sentence structure evaluation failed: {str(e)}"
            ]
        }


def aggregate_evaluations(state: dict) -> dict:
    """
    Combine successful evaluation results into an overall assessment.
    """

    evaluations = state.get("evaluation_results", {})

    successful_scores = {
        name: float(result["score"])
        for name, result in evaluations.items()
        if isinstance(result, dict)
        and isinstance(result.get("score"), (int, float))
        and 0 <= float(result["score"]) <= 100
    }

    if not successful_scores:
        return {
            "overall_score": None,
            "overall_feedback": (
                "Overall evaluation could not be generated because "
                "all individual evaluators failed."
            )
        }

    # Equal weighting across successful evaluators
    overall_score = round(
        sum(successful_scores.values()) / len(successful_scores),
        2
    )

    total_criteria = 6
    completed = len(successful_scores)

    strengths = []
    improvements = []
    individual_feedback = []

    for name, result in evaluations.items():

        if name not in successful_scores:
            continue

        label = name.replace("_", " ").title()

        for item in result.get("strengths", []):
            if isinstance(item, str):
                strengths.append(f"{label}: {item}")

        # Different evaluators use different issue field names.
        for field in ("mistakes", "suggestions", "issues", "observations"):
            for item in result.get(field, []):
                if isinstance(item, dict):
                    description = (
                        item.get("explanation")
                        or item.get("suggestion")
                        or item.get("corrected")
                        or item.get("improved")
                        or item.get("example")
                    )
                    if description:
                        improvements.append(f"{label}: {description}")

                elif isinstance(item, str):
                    improvements.append(f"{label}: {item}")

        feedback = result.get("feedback")

        if isinstance(feedback, str) and feedback.strip():
            individual_feedback.append(f"{label}: {feedback}")

    feedback_parts = [
        f"Your overall speaking score is {overall_score}/100.",
        f"{completed} out of {total_criteria} evaluation criteria completed."
    ]

    if completed < total_criteria:
        feedback_parts.append(
            "This is a partial score because some evaluators did not "
            "return valid results. It may not be directly comparable "
            "with a score based on all six criteria."
        )

    if strengths:
        feedback_parts.append(
            "STRENGTHS:\n- " + "\n- ".join(strengths[:8])
        )

    if improvements:
        feedback_parts.append(
            "AREAS TO IMPROVE:\n- " + "\n- ".join(improvements[:8])
        )

    if individual_feedback:
        feedback_parts.append(
            "INDIVIDUAL FEEDBACK:\n- "
            + "\n- ".join(individual_feedback)
        )

    return {
        "overall_score": overall_score,
        "overall_feedback": "\n\n".join(feedback_parts)
    }


def audio_analysis_node(state: dict) -> dict:
    """
    Analyze audio once and store reusable metrics in graph state.
    """

    audio_bytes = state.get("audio_bytes")

    if not audio_bytes:
        return {
            "audio_metrics": {},
            "errors": ["Audio analysis failed: audio is missing."]
        }

    try:
        metrics = analyze_audio(audio_bytes)

        return {
            "audio_metrics": metrics
        }

    except Exception as e:
        return {
            "audio_metrics": {},
            "errors": [f"Audio analysis failed: {str(e)}"]
        }

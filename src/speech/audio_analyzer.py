
import os
import tempfile

from src.speech.transcriber import load_whisper_model
from src.speech.recorder import get_audio_duration


def analyze_audio(audio_bytes: bytes) -> dict:

    if not audio_bytes:
        raise ValueError("No audio was provided.")

    temp_path = None

    try:
        audio_duration = get_audio_duration(audio_bytes)

        if audio_duration <= 0:
            raise ValueError("Invalid audio duration.")

        with tempfile.NamedTemporaryFile(
            suffix=".wav",
            delete=False
        ) as temp_file:
            temp_file.write(audio_bytes)
            temp_path = temp_file.name

        model = load_whisper_model()

        segments, info = model.transcribe(
            temp_path,
            language="en",
            beam_size=5,
            vad_filter=True,
            word_timestamps=True
        )

        words = []
        pauses = []
        log_probabilities = []
        no_speech_probabilities = []

        previous_end = None
        speech_duration = 0.0

        for segment in segments:

            # Capture Whisper's recognition signals
            log_probabilities.append(float(segment.avg_logprob))
            no_speech_probabilities.append(
                float(segment.no_speech_prob)
            )

            if not segment.words:
                continue

            for word in segment.words:

                start = float(word.start)
                end = float(word.end)

                if end <= start:
                    continue

                if previous_end is not None:
                    pause = max(0.0, start - previous_end)

                    if pause >= 0.5:
                        pauses.append(pause)

                words.append(word.word.strip())
                speech_duration += end - start
                previous_end = max(previous_end or end, end)

        if not words:
            raise ValueError("No speech was detected in the audio.")

        word_count = len(words)

        speaking_rate = word_count / (audio_duration / 60)

        articulation_rate = (
            word_count / (speech_duration / 60)
            if speech_duration > 0
            else 0.0
        )

        total_pause_duration = sum(pauses)

        silence_ratio = max(
            0.0,
            min(
                1.0,
                (audio_duration - speech_duration) / audio_duration
            )
        )

        average_log_probability = (
            sum(log_probabilities) / len(log_probabilities)
            if log_probabilities else None
        )

        average_no_speech_probability = (
            sum(no_speech_probabilities) / len(no_speech_probabilities)
            if no_speech_probabilities else None
        )

        return {
            "audio_duration": round(audio_duration, 2),
            "speech_duration": round(speech_duration, 2),
            "word_count": word_count,
            "speaking_rate_wpm": round(speaking_rate, 2),
            "articulation_rate_wpm": round(articulation_rate, 2),
            "pause_count": len(pauses),
            "average_pause_duration": round(
                sum(pauses) / len(pauses), 2
            ) if pauses else 0.0,
            "longest_pause": round(max(pauses), 2) if pauses else 0.0,
            "total_pause_duration": round(total_pause_duration, 2),
            "silence_ratio": round(silence_ratio, 3),
            "whisper_avg_logprob": round(
                average_log_probability, 3
            ) if average_log_probability is not None else None,
            "whisper_no_speech_probability": round(
                average_no_speech_probability, 3
            ) if average_no_speech_probability is not None else None
        }

    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)

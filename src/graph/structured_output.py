
import time


def invoke_with_strict_json_retry(
    chain,
    inputs: dict,
    max_attempts: int = 3
):
    """
    Invoke a strict JSON-output chain with bounded retries.

    Retries only Groq's specific json_validate_failed error.
    Other errors are raised immediately.
    """

    for attempt in range(max_attempts):
        try:
            return chain.invoke(inputs)

        except Exception as e:
            error_body = getattr(e, "body", None)

            error_details = (
                error_body.get("error", {})
                if isinstance(error_body, dict)
                else {}
            )

            is_json_validation_error = (
                getattr(e, "status_code", None) == 400
                and error_details.get("code") == "json_validate_failed"
            )

            if not is_json_validation_error or attempt == max_attempts - 1:
                raise

            wait_seconds = attempt + 1

            print(
                f"Strict JSON validation failed. "
                f"Retrying in {wait_seconds} second(s)... "
                f"Attempt {attempt + 2}/{max_attempts}"
            )

            time.sleep(wait_seconds)

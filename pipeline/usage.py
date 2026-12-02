"""Reported API consumption and approximate input sizes are kept separate."""


def estimate_text_tokens(text: str) -> int:
    """Use the memory budget's ASCII/Unicode heuristic, not a model tokenizer."""
    ascii_chars = sum(ord(char) < 128 for char in text)
    return (ascii_chars + 3) // 4 + len(text) - ascii_chars


def summarize_usage(calls: list[dict]) -> dict:
    reported = [call for call in calls if call['input_tokens'] is not None]
    input_tokens = sum(call['input_tokens'] for call in reported)
    output_tokens = sum(call['output_tokens'] for call in reported)
    return {
        'call_count': len(calls),
        'reported_calls': len(reported),
        'failed_calls': sum(call['status'] == 'error' for call in calls),
        'input_tokens': input_tokens if reported or not calls else None,
        'output_tokens': output_tokens if reported or not calls else None,
        'total_tokens': input_tokens + output_tokens if reported or not calls else None,
        'peak_input_tokens': max((call['input_tokens'] if call['input_tokens'] is not None
                                  else call['estimated_input_tokens'] for call in calls), default=0),
        'peak_input_estimated': len(reported) < len(calls),
        'calls': [dict(call) for call in calls],
    }

"""Response parsing for structured triage output."""

import json
import re

DEFAULT_VALUES = {
    "category": "other",
    "priority": "medium",
    "assigned_team": "L1",
    "summary": "Unable to parse model response",
}


def extract_json_block(text):
    """Pull the first JSON object out of a text blob.

    Looks for ```json fenced blocks first, then falls back to the
    first { ... } substring.
    """
    # Try fenced code block
    m = re.search(r"```(?:json)?\s*\n?({.*?})\s*```", text, re.DOTALL)
    if m:
        return m.group(1)
    # Try bare JSON object
    m = re.search(r"(\{.*\})", text, re.DOTALL)
    if m:
        return m.group(1)
    return None


def parse_triage_response(raw_text):
    """Parse the model's structured response into a dict.

    Attempts JSON extraction first (preferred). Falls back to
    regex-based label extraction for backwards compatibility.
    """
    # --- Try JSON first ---
    json_str = extract_json_block(raw_text)
    if json_str:
        try:
            data = json.loads(json_str)
            result = {}
            for key in DEFAULT_VALUES:
                result[key] = data.get(key, DEFAULT_VALUES[key])
            return result
        except (json.JSONDecodeError, TypeError):
            pass  # fall through to regex

    # --- Regex fallback (label: value lines) ---
    result = {}
    for field in ["CATEGORY", "PRIORITY", "ASSIGNED_TEAM", "SUMMARY"]:
        match = re.search(rf"{field}:\s*(.+)", raw_text)
        if match:
            result[field.lower()] = match.group(1).strip()
        else:
            result[field.lower()] = DEFAULT_VALUES[field.lower()]

    return result
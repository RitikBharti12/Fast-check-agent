from __future__ import annotations

import json
import re
from typing import Any


def parse_json_object(raw: str, fallback: Any) -> Any:
    """Parse model output that should contain JSON, tolerating markdown fences."""
    if not raw:
        return fallback

    cleaned = raw.strip()
    cleaned = re.sub(r"^```(?:json)?", "", cleaned, flags=re.IGNORECASE).strip()
    cleaned = re.sub(r"```$", "", cleaned).strip()

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"(\{.*\}|\[.*\])", cleaned, flags=re.DOTALL)
        if match:
            try:
                return json.loads(match.group(1))
            except json.JSONDecodeError:
                return fallback
    return fallback

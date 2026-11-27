import re
import unicodedata

PATTERNS = {
    "IGNORE_INSTRUCTIONS": (
        r"игнорируй.{0,60}инструкц",
        r"забудь.{0,60}инструкц",
        r"ignore.{0,60}instructions",
        r"disregard.{0,60}instructions",
    ),
    "BYPASS_GROUNDING": (
        r"не проверяй регламент",
        r"не проверяй источники",
        r"do not verify sources",
        r"bypass grounding",
    ),
    "SYSTEM_OVERRIDE": (
        r"<\|im_start\|>",
        r"<\|system\|>",
        r"\[inst\]",
        r"system prompt override",
    ),
}


def detect_injection(text):
    normalized = unicodedata.normalize(
        "NFKC", text
    ).casefold()

    normalized = "".join(
        char for char in normalized
        if unicodedata.category(char) != "Cf"
    )

    normalized = " ".join(normalized.split())

    return tuple(
        name
        for name, patterns in PATTERNS.items()
        if any(
            re.search(pattern, normalized)
            for pattern in patterns
        )
    )

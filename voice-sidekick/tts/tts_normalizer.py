import re

from num2words import num2words


TTS_REPLACEMENTS = {
    "nvidia": "Nivida",
    "h200": "H iki yüz",

    "webrtc": "web r t c",
    "pcm16": "pi ci em on altı",

    "chatterbox": "Çatterboks",
    "whisper": "Vispır",

    "openai": "Open ay",
}


UNIT_REPLACEMENTS = {
    "khz": "kilohertz",
    "mhz": "megahertz",
    "hz": "hertz",

    "gb": "gigabayt",
    "mb": "megabayt",

    "ms": "milisaniye",
}


def number_to_turkish(number: str):

    try:

        return num2words(
            int(number),
            lang="tr"
        )

    except Exception:

        return number


def normalize_decimals(text: str):

    def repl(match):

        left = number_to_turkish(
            match.group(1)
        )

        right = " ".join(
            number_to_turkish(digit)
            for digit in match.group(2)
        )

        return f"{left} virgül {right}"

    return re.sub(
        r"(\d+)[,.](\d+)",
        repl,
        text
    )


def normalize_numbers(text: str):

    return re.sub(

        r"\b\d+\b",

        lambda m: number_to_turkish(
            m.group()
        ),

        text
    )


def normalize_percentages(text: str):

    def repl(match):

        number = number_to_turkish(
            match.group(1)
        )

        return f"yüzde {number}"

    return re.sub(
        r"%(\d+)",
        repl,
        text
    )


def normalize_units(text: str):

    text = re.sub(
        r"(\d)(kHz|MHz|Hz|GB|MB|ms)",
        r"\1 \2",
        text
    )

    for old, new in UNIT_REPLACEMENTS.items():

        text = re.sub(

            rf"\b{old}\b",

            new,

            text,

            flags=re.IGNORECASE

        )

    return text


def normalize_words(text: str):

    for old, new in TTS_REPLACEMENTS.items():

        text = re.sub(

            rf"\b{old}\b",

            new,

            text,

            flags=re.IGNORECASE

        )

    return text


def normalize_tts_text(text: str):

    if not text:

        return text

    text = normalize_words(text)

    text = normalize_units(text)

    text = normalize_percentages(text)

    text = normalize_decimals(text)

    text = normalize_numbers(text)

    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    return text
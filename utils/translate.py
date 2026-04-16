import csv
import os
import re


TOKEN_PATTERN = re.compile(r"[\u0900-\u097F]+|[A-Za-z0-9']+|[^\w\s]", re.UNICODE)
DEFAULT_LEXICON = "resources/maithili_technical_lexicon.tsv"


def load_lexicon(path: str = DEFAULT_LEXICON) -> dict[str, str]:
    if not os.path.exists(path):
        return {}

    lexicon = {}
    with open(path, "r", encoding="utf-8") as handle:
        reader = csv.reader(handle, delimiter="\t")
        for row in reader:
            if len(row) < 2 or row[0].startswith("#"):
                continue
            source, target = row[0].strip().lower(), row[1].strip()
            if source:
                lexicon[source] = target
    return lexicon


def _tokenize(text: str) -> list[str]:
    return TOKEN_PATTERN.findall(text)


def translate(text: str, lexicon_path: str = DEFAULT_LEXICON) -> str:
    lexicon = load_lexicon(lexicon_path)
    if not lexicon:
        return text

    tokens = _tokenize(text)
    lowered = [token.lower() for token in tokens]
    translated: list[str] = []
    index = 0

    max_window = 4
    while index < len(tokens):
        matched = False
        for window in range(max_window, 0, -1):
            if index + window > len(tokens):
                continue
            phrase = " ".join(lowered[index : index + window])
            if phrase in lexicon:
                translated.append(lexicon[phrase])
                index += window
                matched = True
                break
        if matched:
            continue

        token = tokens[index]
        translated.append(lexicon.get(token.lower(), token))
        index += 1

    return " ".join(translated)

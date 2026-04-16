import re


TOKEN_PATTERN = re.compile(r"[\u0900-\u097F]+|[A-Za-z']+|[0-9]+|[^\w\s]", re.UNICODE)
DEVANAGARI_PATTERN = re.compile(r"[\u0900-\u097F]")

ENGLISH_TECHNICAL_IPA = {
    "acoustic": "əkustɪk",
    "allophone": "æləfoʊn",
    "cepstrum": "kɛpstrəm",
    "decoder": "dɪkoʊdər",
    "formant": "fɔrmənt",
    "frequency": "frikwənsi",
    "hmm": "eɪtʃɛmɛm",
    "language": "læŋgwɪdʒ",
    "likelihood": "laɪklihʊd",
    "mfcc": "ɛmɛfɛfsiːsiː",
    "phoneme": "foʊniːm",
    "probability": "prɑbəˈbɪləti",
    "signal": "sɪgnəl",
    "spectrogram": "spɛktrəgræm",
    "spectrum": "spɛktrəm",
    "stochastic": "stoʊkæstɪk",
    "token": "toʊkən",
    "utterance": "ʌtərəns",
}

HINGLISH_IPA = {
    "aur": "ɔːr",
    "hai": "hɛː",
    "hain": "hɛ̃ː",
    "hum": "ɦəm",
    "isme": "ɪsmeː",
    "ka": "kɑː",
    "ki": "kiː",
    "kya": "kjaː",
    "mein": "mẽː",
    "nahi": "nəɦiː",
    "se": "seː",
    "tha": "t̪ʰɑː",
    "thi": "t̪ʰiː",
    "toh": "toː",
    "ye": "jeː",
    "yah": "jəɦ",
}

INDEPENDENT_VOWELS = {
    "अ": "ə",
    "आ": "aː",
    "इ": "ɪ",
    "ई": "iː",
    "उ": "ʊ",
    "ऊ": "uː",
    "ए": "eː",
    "ऐ": "ɛː",
    "ओ": "oː",
    "औ": "ɔː",
    "ऋ": "rɪ",
}

MATRAS = {
    "ा": "aː",
    "ि": "ɪ",
    "ी": "iː",
    "ु": "ʊ",
    "ू": "uː",
    "े": "eː",
    "ै": "ɛː",
    "ो": "oː",
    "ौ": "ɔː",
    "ृ": "rɪ",
}

CONSONANTS = {
    "क": "k",
    "ख": "kʰ",
    "ग": "g",
    "घ": "gʱ",
    "ङ": "ŋ",
    "च": "tʃ",
    "छ": "tʃʰ",
    "ज": "dʒ",
    "झ": "dʒʱ",
    "ञ": "ɲ",
    "ट": "ʈ",
    "ठ": "ʈʰ",
    "ड": "ɖ",
    "ढ": "ɖʱ",
    "ण": "ɳ",
    "त": "t̪",
    "थ": "t̪ʰ",
    "द": "d̪",
    "ध": "d̪ʱ",
    "न": "n",
    "प": "p",
    "फ": "pʰ",
    "ब": "b",
    "भ": "bʱ",
    "म": "m",
    "य": "j",
    "र": "r",
    "ल": "l",
    "व": "ʋ",
    "श": "ʃ",
    "ष": "ʂ",
    "स": "s",
    "ह": "ɦ",
    "ड़": "ɽ",
    "ढ़": "ɽʱ",
    "क्ष": "kʂ",
    "ज्ञ": "gj",
}

SIGNS = {
    "ं": "̃",
    "ँ": "̃",
    "ः": "h",
    "़": "",
    "्": "",
}

ROMAN_MULTIGRAPHS = [
    ("tch", "tʃ"),
    ("chh", "tʃʰ"),
    ("ch", "tʃ"),
    ("sh", "ʃ"),
    ("zh", "ʒ"),
    ("kh", "kʰ"),
    ("gh", "gʱ"),
    ("ph", "pʰ"),
    ("bh", "bʱ"),
    ("th", "tʰ"),
    ("dh", "d̪ʱ"),
    ("aa", "aː"),
    ("ee", "iː"),
    ("ii", "iː"),
    ("oo", "uː"),
    ("ou", "au"),
    ("ai", "ai"),
    ("au", "au"),
    ("ng", "ŋ"),
]

ROMAN_CHARS = {
    "a": "ə",
    "b": "b",
    "c": "k",
    "d": "d",
    "e": "e",
    "f": "f",
    "g": "g",
    "h": "ɦ",
    "i": "ɪ",
    "j": "dʒ",
    "k": "k",
    "l": "l",
    "m": "m",
    "n": "n",
    "o": "o",
    "p": "p",
    "q": "k",
    "r": "r",
    "s": "s",
    "t": "t",
    "u": "u",
    "v": "ʋ",
    "w": "ʋ",
    "x": "ks",
    "y": "j",
    "z": "z",
}


def _is_devanagari(token: str) -> bool:
    return bool(DEVANAGARI_PATTERN.search(token))


def _roman_to_ipa(token: str) -> str:
    lower = token.lower()
    if lower in ENGLISH_TECHNICAL_IPA:
        return ENGLISH_TECHNICAL_IPA[lower]
    if lower in HINGLISH_IPA:
        return HINGLISH_IPA[lower]

    ipa_parts = []
    index = 0
    while index < len(lower):
        matched = False
        for grapheme, phoneme in ROMAN_MULTIGRAPHS:
            if lower.startswith(grapheme, index):
                ipa_parts.append(phoneme)
                index += len(grapheme)
                matched = True
                break
        if matched:
            continue

        character = lower[index]
        if character in ROMAN_CHARS:
            ipa_parts.append(ROMAN_CHARS[character])
        else:
            ipa_parts.append(character)
        index += 1

    ipa = "".join(ipa_parts)
    ipa = re.sub(r"ə$", "", ipa)
    return ipa


def _devanagari_to_ipa(token: str) -> str:
    ipa_parts: list[str] = []
    index = 0
    while index < len(token):
        character = token[index]

        if character in INDEPENDENT_VOWELS:
            ipa_parts.append(INDEPENDENT_VOWELS[character])
            index += 1
            continue

        if character in CONSONANTS:
            base = CONSONANTS[character]
            next_character = token[index + 1] if index + 1 < len(token) else ""

            if next_character == "्":
                ipa_parts.append(base)
                index += 2
                continue

            if next_character in MATRAS:
                ipa_parts.append(base + MATRAS[next_character])
                index += 2
                continue

            ipa_parts.append(base + "ə")
            index += 1
            continue

        if character in SIGNS:
            ipa_parts.append(SIGNS[character])
            index += 1
            continue

        ipa_parts.append(character)
        index += 1

    ipa = "".join(ipa_parts)
    ipa = re.sub(r"ə̃", "ə̃", ipa)
    ipa = re.sub(r"ə$", "", ipa)
    return ipa


def to_ipa(text: str) -> str:
    converted = []
    for token in TOKEN_PATTERN.findall(text):
        if token.isspace():
            continue
        if _is_devanagari(token):
            converted.append(_devanagari_to_ipa(token))
        elif token.isalpha() or "'" in token:
            converted.append(_roman_to_ipa(token))
        else:
            converted.append(token)
    return " ".join(converted)

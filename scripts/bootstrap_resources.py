import os


CORE_TRANSLATIONS = {
    "acoustic": "ध्वनिक",
    "adversarial": "विरोधी",
    "alignment": "संरेखण",
    "allophone": "ऐलोफोन",
    "analysis": "विश्लेषण",
    "anti spoofing": "नकली-रोध",
    "audio": "ऑडियो",
    "beam search": "बीम खोज",
    "cepstrum": "सेप्स्ट्रम",
    "classifier": "वर्गीकारक",
    "code switching": "कोड-स्विचिंग",
    "constrained decoding": "सीमित डिकोडिंग",
    "corpus": "कॉर्पस",
    "decoder": "डिकोडर",
    "denoising": "शोर-निरोध",
    "embedding": "एम्बेडिंग",
    "energy": "ऊर्जा",
    "feature": "विशेषता",
    "filterbank": "फिल्टर-बैंक",
    "formant": "फॉर्मेंट",
    "frame": "फ्रेम",
    "frequency": "आवृत्ति",
    "hindi": "हिन्दी",
    "ipa": "आईपीए",
    "language identification": "भाषा-पहचान",
    "lecture": "व्याख्यान",
    "lexicon": "शब्द-संग्रह",
    "lfcc": "एलएफसीसी",
    "logit bias": "लॉजिट-बायस",
    "maithili": "मैथिली",
    "mel": "मेल",
    "mfcc": "एमएफसीसी",
    "ngram": "एन-ग्राम",
    "normalization": "सामान्यीकरण",
    "phoneme": "ध्वनिम",
    "pitch": "पिच",
    "probability": "प्रायिकता",
    "prosody": "स्वर-लय",
    "resynthesis": "पुनः-संश्लेषण",
    "segment": "खंड",
    "semantic": "अर्थगत",
    "signal": "संकेत",
    "speaker": "वक्ता",
    "spectrogram": "स्पेक्ट्रोग्राम",
    "spectrum": "स्पेक्ट्रम",
    "speech": "बोली",
    "stochastic": "स्टोकेस्टिक",
    "syllabus": "पाठ्यक्रम",
    "token": "टोकन",
    "transcript": "लिप्यंतरण",
    "translation": "अनुवाद",
    "utterance": "उच्चारण",
    "voice": "आवाज",
    "warping": "वक्रीकरण",
}

TECHNICAL_NOUNS = [
    "accuracy",
    "activation",
    "algorithm",
    "amplitude",
    "annotation",
    "architecture",
    "attention",
    "augmentation",
    "bandwidth",
    "baseline",
    "boundary",
    "channel",
    "checkpoint",
    "cloning",
    "coarticulation",
    "component",
    "contour",
    "context",
    "coefficient",
    "dataset",
    "deviation",
    "dictionary",
    "dimension",
    "distortion",
    "distribution",
    "duration",
    "encoder",
    "epsilon",
    "error",
    "evaluation",
    "experiment",
    "extraction",
    "frontend",
    "generalization",
    "gradient",
    "heuristic",
    "hypothesis",
    "inference",
    "intonation",
    "language",
    "layer",
    "likelihood",
    "loss",
    "manifold",
    "mapping",
    "matrix",
    "metric",
    "model",
    "module",
    "noise",
    "objective",
    "optimizer",
    "output",
    "parameter",
    "pipeline",
    "posterior",
    "precision",
    "prediction",
    "preprocessing",
    "prosody",
    "quality",
    "rate",
    "recognition",
    "reference",
    "representation",
    "resampling",
    "robustness",
    "sample",
    "score",
    "sequence",
    "speaker",
    "state",
    "stride",
    "structure",
    "switch",
    "system",
    "target",
    "teacher",
    "temperature",
    "template",
    "threshold",
    "timestamp",
    "training",
    "trajectory",
    "vector",
    "vocabulary",
    "waveform",
    "window",
]

TECHNICAL_MODIFIERS = [
    "acoustic",
    "adversarial",
    "attention",
    "beam",
    "bilingual",
    "boundary",
    "classroom",
    "contextual",
    "constrained",
    "crosslingual",
    "dynamic",
    "energy",
    "english",
    "frame",
    "fundamental",
    "grapheme",
    "hidden",
    "hindi",
    "language",
    "lexical",
    "linguistic",
    "logit",
    "lowresource",
    "mel",
    "multilingual",
    "parallel",
    "phonetic",
    "phoneme",
    "pitch",
    "prosodic",
    "reference",
    "robust",
    "semantic",
    "speaker",
    "spectral",
    "speech",
    "stochastic",
    "switch",
    "syllable",
    "technical",
    "temporal",
    "token",
    "utterance",
    "voice",
    "warped",
    "zero shot",
]

COURSE_SENTENCES = [
    "speech signal analysis covers sampling quantization spectrograms cepstrum and mel frequency processing",
    "robust code switching transcription requires language identification constrained decoding and denoising",
    "frame level language identification predicts english and hindi boundaries at fine temporal resolution",
    "the syllabus includes acoustic phonetics probability models hidden markov models and neural sequence learning",
    "prosody transfer aligns pitch and energy contours with dynamic time warping for lecture style preservation",
    "anti spoofing is evaluated with lfcc features equal error rate and bona fide versus spoof labels",
    "adversarial robustness measures the epsilon needed to flip prediction while maintaining high snr",
    "speaker embeddings capture timbre identity and support zero shot voice cloning across languages",
    "the target maithili translation lexicon keeps technical terms consistent throughout the lecture",
    "report every ablation with clear metrics including wer mcd switch precision and eer",
]


LATIN_TO_DEV = {
    "a": "अ",
    "b": "ब",
    "c": "क",
    "d": "द",
    "e": "ए",
    "f": "फ",
    "g": "ग",
    "h": "ह",
    "i": "इ",
    "j": "ज",
    "k": "क",
    "l": "ल",
    "m": "म",
    "n": "न",
    "o": "ओ",
    "p": "प",
    "q": "क",
    "r": "र",
    "s": "स",
    "t": "ट",
    "u": "उ",
    "v": "व",
    "w": "व",
    "x": "क्स",
    "y": "य",
    "z": "ज",
    " ": " ",
    "-": "-",
}


def transliterate_latin(term: str) -> str:
    pieces = []
    for character in term.lower():
        pieces.append(LATIN_TO_DEV.get(character, character))
    return "".join(pieces)


def build_lexicon() -> dict[str, str]:
    lexicon = dict(CORE_TRANSLATIONS)

    for noun in TECHNICAL_NOUNS:
        lexicon.setdefault(noun, transliterate_latin(noun))

    for modifier in TECHNICAL_MODIFIERS:
        lexicon.setdefault(modifier, transliterate_latin(modifier))

    for modifier in TECHNICAL_MODIFIERS:
        for noun in TECHNICAL_NOUNS:
            phrase = f"{modifier} {noun}"
            lexicon.setdefault(phrase, f"{transliterate_latin(modifier)} {transliterate_latin(noun)}")
            if len(lexicon) >= 540:
                return dict(sorted(lexicon.items()))

    return dict(sorted(lexicon.items()))


def write_lines(path: str, lines: list[str]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


def write_lexicon(path: str, lexicon: dict[str, str]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for source, target in lexicon.items():
            handle.write(f"{source}\t{target}\n")


def main():
    lexicon = build_lexicon()
    write_lexicon("resources/maithili_technical_lexicon.tsv", lexicon)
    write_lines("resources/technical_terms.txt", sorted(set(list(CORE_TRANSLATIONS) + TECHNICAL_NOUNS + TECHNICAL_MODIFIERS)))
    write_lines("resources/syllabus_seed_corpus.txt", COURSE_SENTENCES)
    print(f"generated_entries={len(lexicon)}")


if __name__ == "__main__":
    main()

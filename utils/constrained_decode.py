import json
import os
import re
from collections import Counter, defaultdict

import torch
import torchaudio
import whisper
import whisper.decoding as whisper_decoding
from whisper.audio import SAMPLE_RATE as WHISPER_SAMPLE_RATE

from utils.audio_utils import segment_audio


WORD_PATTERN = re.compile(r"[\u0900-\u097F]+|[A-Za-z0-9']+")
TEXT_TOKEN_PATTERN = re.compile(r"[\u0900-\u097F]+|[A-Za-z0-9']+|[^\w\s]", re.UNICODE)
GENERIC_TERM_BLOCKLIST = {
    "audio",
    "class",
    "data",
    "english",
    "feature",
    "frame",
    "hindi",
    "language",
    "model",
    "output",
    "sample",
    "speaker",
    "speech",
    "system",
    "token",
}


class NGramLanguageModel:
    def __init__(self, order: int = 3):
        self.order = order
        self.context_counts: dict[tuple[str, ...], Counter[str]] = defaultdict(Counter)
        self.vocabulary: Counter[str] = Counter()

    @staticmethod
    def tokenize(text: str) -> list[str]:
        return WORD_PATTERN.findall(text.lower())

    def fit(self, lines: list[str]) -> "NGramLanguageModel":
        for line in lines:
            words = ["<s>"] * (self.order - 1) + self.tokenize(line) + ["</s>"]
            for index in range(self.order - 1, len(words)):
                context = tuple(words[index - self.order + 1 : index])
                word = words[index]
                self.context_counts[context][word] += 1
                self.vocabulary[word] += 1
        return self

    def fit_from_file(self, path: str) -> "NGramLanguageModel":
        if not os.path.exists(path):
            return self
        with open(path, "r", encoding="utf-8") as handle:
            self.fit([line.strip() for line in handle if line.strip()])
        return self

    def _candidate_counter(self, history_words: list[str]) -> Counter[str]:
        padded_history = ["<s>"] * max(0, self.order - 1 - len(history_words)) + history_words[-(self.order - 1) :]
        for backoff in range(self.order - 1, -1, -1):
            context = tuple(padded_history[-backoff:]) if backoff > 0 else tuple()
            if context in self.context_counts:
                return self.context_counts[context]
        return Counter(self.vocabulary)

    def top_next_words(self, history_words: list[str], top_k: int = 8) -> list[str]:
        counter = self._candidate_counter(history_words)
        return [word for word, _ in counter.most_common(top_k) if word != "</s>"]


def load_technical_terms(path: str) -> list[str]:
    if not path or not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as handle:
        return [line.strip().lower() for line in handle if line.strip() and not line.startswith("#")]


class SyllabusConstraintLogitFilter(whisper_decoding.LogitFilter):
    def __init__(
        self,
        tokenizer,
        sample_begin: int,
        language_model: NGramLanguageModel,
        technical_terms: list[str],
        lm_bias: float = 0.7,
        term_bias: float = 1.5,
        top_k: int = 4,
    ):
        self.tokenizer = tokenizer
        self.sample_begin = sample_begin
        self.language_model = language_model
        self.lm_bias = lm_bias
        self.term_bias = term_bias
        self.top_k = top_k
        self.technical_terms = []

        for term in technical_terms:
            encoded = tokenizer.encode(" " + term.strip())
            is_multi_word = len(term.split()) > 1
            is_specific_single_word = term not in GENERIC_TERM_BLOCKLIST and len(term) >= 8
            if encoded and (is_multi_word or is_specific_single_word):
                self.technical_terms.append((term, term.split()[0], encoded))

    @staticmethod
    def _prefix_overlap(history: list[int], candidate: list[int]) -> int:
        maximum = min(len(history), len(candidate) - 1)
        for overlap in range(maximum, 0, -1):
            if history[-overlap:] == candidate[:overlap]:
                return overlap
        return 0

    def apply(self, logits: torch.Tensor, tokens: torch.Tensor):
        for batch_index in range(tokens.size(0)):
            history_tokens = tokens[batch_index, self.sample_begin :].tolist()
            decoded = self.tokenizer.decode(history_tokens).strip().lower()
            history_words = self.language_model.tokenize(decoded)
            next_words = self.language_model.top_next_words(history_words, top_k=self.top_k)
            word_ranks = {word: rank for rank, word in enumerate(next_words)}

            for word, rank in word_ranks.items():
                encoded = self.tokenizer.encode(" " + word)
                if encoded:
                    logits[batch_index, encoded[0]] += max(self.lm_bias - 0.15 * rank, 0.0)

            for term, first_word, encoded in self.technical_terms:
                overlap = self._prefix_overlap(history_tokens, encoded)
                if overlap > 0 and overlap < len(encoded):
                    logits[batch_index, encoded[overlap]] += self.term_bias / float(len(encoded) - overlap)
                elif first_word in word_ranks and len(encoded) > 1:
                    logits[batch_index, encoded[0]] += self.lm_bias + (self.term_bias * 0.5)


def looks_degenerate(text: str, compression_ratio: float, max_ngram_repetitions: int = 5) -> bool:
    if compression_ratio >= 2.6:
        return True

    words = NGramLanguageModel.tokenize(text)
    if len(words) < 12:
        return False

    for ngram_size in (2, 3, 4):
        counts: Counter[tuple[str, ...]] = Counter(
            tuple(words[index : index + ngram_size])
            for index in range(0, max(0, len(words) - ngram_size + 1))
        )
        if counts and counts.most_common(1)[0][1] >= max_ngram_repetitions:
            return True
    return False


def _is_word_token(token: str) -> bool:
    return bool(WORD_PATTERN.fullmatch(token))


def _detokenize(tokens: list[str]) -> str:
    text = ""
    no_space_before = {".", ",", "?", "!", ";", ":", "%", ")", "]", "}"}
    no_space_after = {"(", "[", "{"}

    for token in tokens:
        if not text:
            text = token
        elif token in no_space_before:
            text += token
        elif text[-1] in no_space_after:
            text += token
        else:
            text += " " + token
    return text


def _trim_repeated_trailing_prefix(tokens: list[str], max_phrase_tokens: int = 14, min_prefix_tokens: int = 3) -> tuple[list[str], int]:
    for prefix_len in range(min(max_phrase_tokens, len(tokens) // 2), min_prefix_tokens - 1, -1):
        suffix = tokens[-prefix_len:]
        if not any(_is_word_token(token) for token in suffix):
            continue

        normalized_suffix = [token.lower() for token in suffix]
        for phrase_len in range(prefix_len + 1, max_phrase_tokens + 1):
            phrase_start = len(tokens) - prefix_len - phrase_len
            if phrase_start < 0:
                continue
            phrase = tokens[phrase_start : phrase_start + phrase_len]
            if [token.lower() for token in phrase[:prefix_len]] == normalized_suffix:
                return tokens[:-prefix_len], prefix_len

    return tokens, 0


def collapse_repeated_phrases(
    text: str,
    max_phrase_tokens: int = 12,
    min_phrase_tokens: int = 2,
) -> tuple[str, int]:
    tokens = TEXT_TOKEN_PATTERN.findall(text)
    output_tokens: list[str] = []
    removed_tokens = 0
    index = 0

    while index < len(tokens):
        collapsed = False
        max_span = min(max_phrase_tokens, (len(tokens) - index) // 2)

        for span in range(min_phrase_tokens, max_span + 1):
            phrase = tokens[index : index + span]
            if not any(_is_word_token(token) for token in phrase):
                continue

            normalized_phrase = [token.lower() for token in phrase]
            repetitions = 1
            while index + (repetitions + 1) * span <= len(tokens):
                candidate = tokens[index + repetitions * span : index + (repetitions + 1) * span]
                if [token.lower() for token in candidate] != normalized_phrase:
                    break
                repetitions += 1

            if repetitions >= 2:
                output_tokens.extend(phrase)
                removed_tokens += (repetitions - 1) * span
                index += repetitions * span
                collapsed = True
                break

        if not collapsed:
            output_tokens.append(tokens[index])
            index += 1

    output_tokens, trimmed_tokens = _trim_repeated_trailing_prefix(output_tokens)
    return _detokenize(output_tokens), removed_tokens + trimmed_tokens


class ConstrainedDecodingTask(whisper_decoding.DecodingTask):
    def __init__(
        self,
        model,
        options,
        language_model: NGramLanguageModel,
        technical_terms: list[str],
        lm_bias: float,
        term_bias: float,
    ):
        super().__init__(model, options)
        self.logit_filters.append(
            SyllabusConstraintLogitFilter(
                tokenizer=self.tokenizer,
                sample_begin=self.sample_begin,
                language_model=language_model,
                technical_terms=technical_terms,
                lm_bias=lm_bias,
                term_bias=term_bias,
            )
        )


def decode_with_constraints(
    model,
    mel: torch.Tensor,
    options: whisper_decoding.DecodingOptions,
    language_model: NGramLanguageModel,
    technical_terms: list[str],
    lm_bias: float = 1.5,
    term_bias: float = 4.0,
):
    if mel.ndim == 2:
        mel = mel.unsqueeze(0)
    task = ConstrainedDecodingTask(
        model=model,
        options=options,
        language_model=language_model,
        technical_terms=technical_terms,
        lm_bias=lm_bias,
        term_bias=term_bias,
    )
    results = task.run(mel)
    return results[0] if len(results) == 1 else results


class ConstrainedWhisperTranscriber:
    def __init__(
        self,
        model_name: str = "base",
        syllabus_corpus_path: str = "resources/syllabus_seed_corpus.txt",
        technical_terms_path: str = "resources/technical_terms.txt",
        language: str | None = None,
        beam_size: int = 5,
        lm_bias: float = 0.7,
        term_bias: float = 1.5,
        device: str = "cpu",
    ):
        self.model_name = model_name
        self.model = whisper.load_model(model_name, device=device)
        self.language = language
        self.beam_size = beam_size
        self.lm_bias = lm_bias
        self.term_bias = term_bias
        self.language_model = NGramLanguageModel(order=3).fit_from_file(syllabus_corpus_path)
        self.technical_terms = load_technical_terms(technical_terms_path)

    def transcribe_waveform(
        self,
        waveform: torch.Tensor,
        sample_rate: int,
        window_seconds: float = 30.0,
        hop_seconds: float = 30.0,
        max_segments: int | None = None,
    ) -> dict[str, object]:
        if waveform.ndim == 2:
            waveform = waveform.mean(dim=0)
        if sample_rate != WHISPER_SAMPLE_RATE:
            waveform = torchaudio.functional.resample(waveform.unsqueeze(0), sample_rate, WHISPER_SAMPLE_RATE).squeeze(0)
            sample_rate = WHISPER_SAMPLE_RATE

        options = whisper_decoding.DecodingOptions(
            language=self.language,
            task="transcribe",
            without_timestamps=True,
            beam_size=self.beam_size,
            fp16=False,
            temperature=0.0,
        )

        segments = []
        transcripts = []
        total_samples = waveform.numel()

        for segment_index, (start_sample, segment) in enumerate(
            segment_audio(waveform, sample_rate, window_seconds=window_seconds, hop_seconds=hop_seconds)
        ):
            if max_segments is not None and segment_index >= max_segments:
                break
            mel = whisper.log_mel_spectrogram(whisper.pad_or_trim(segment)).to(self.model.device)
            result = decode_with_constraints(
                model=self.model,
                mel=mel,
                options=options,
                language_model=self.language_model,
                technical_terms=self.technical_terms,
                lm_bias=self.lm_bias,
                term_bias=self.term_bias,
            )
            used_fallback = False
            if looks_degenerate(result.text, result.compression_ratio):
                result = self.model.decode(mel, options)
                used_fallback = True
            segment_length = min(int(window_seconds * sample_rate), total_samples - start_sample)
            text = result.text.strip()
            text, removed_repeat_tokens = collapse_repeated_phrases(text)
            transcripts.append(text)
            segments.append(
                {
                    "start_sec": round(start_sample / sample_rate, 3),
                    "end_sec": round((start_sample + segment_length) / sample_rate, 3),
                    "text": text,
                    "avg_logprob": result.avg_logprob,
                    "compression_ratio": result.compression_ratio,
                    "used_unconstrained_fallback": used_fallback,
                    "removed_repeat_tokens": removed_repeat_tokens,
                }
            )

        return {
            "text": " ".join(fragment for fragment in transcripts if fragment).strip(),
            "segments": segments,
            "model_name": self.model_name,
            "technical_terms_used": self.technical_terms,
        }


def save_transcription(path: str, transcription: dict[str, object]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(transcription, handle, ensure_ascii=False, indent=2)

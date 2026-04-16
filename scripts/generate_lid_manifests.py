import argparse
import json
import os
import re
import sys
from collections import Counter

import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from utils.audio_utils import load_audio, save_audio


TOKEN_PATTERN = re.compile(r"[\u0900-\u097F]+|[A-Za-z0-9']+|[^\w\s]", re.UNICODE)
WORD_PATTERN = re.compile(r"[\u0900-\u097F]+|[A-Za-z0-9']+", re.UNICODE)

ENGLISH_LABEL = 0
HINDI_LABEL = 1
IGNORE_LABEL = -100

ROMANIZED_HINDI_WORDS = {
    "accha",
    "acha",
    "achha",
    "aap",
    "apna",
    "apni",
    "aur",
    "bahut",
    "bhagwan",
    "bhai",
    "chai",
    "desh",
    "dhanyavaad",
    "didi",
    "ek",
    "ghar",
    "haan",
    "hai",
    "hain",
    "ham",
    "hum",
    "janata",
    "ji",
    "ka",
    "kar",
    "karo",
    "karna",
    "karne",
    "ki",
    "koi",
    "kripa",
    "kya",
    "kyon",
    "lekin",
    "log",
    "mahila",
    "mera",
    "meri",
    "mujhe",
    "namaste",
    "nahi",
    "par",
    "pradhan",
    "sabka",
    "samaj",
    "shakti",
    "shanti",
    "sirf",
    "tha",
    "thi",
    "unka",
    "unki",
    "uska",
    "uski",
    "vah",
    "vidya",
    "yahi",
    "ye",
    "yeh",
}

AMBIGUOUS_ROMAN_WORDS = {
    "india",
    "log",
    "the",
    "to",
}


def read_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def tokenize_text(text: str) -> list[str]:
    return TOKEN_PATTERN.findall(text)


def is_word(token: str) -> bool:
    return bool(WORD_PATTERN.fullmatch(token))


def classify_token_language(token: str) -> int | None:
    if not is_word(token):
        return None
    if re.search(r"[\u0900-\u097F]", token):
        return HINDI_LABEL

    lower = token.lower()
    if lower in AMBIGUOUS_ROMAN_WORDS:
        return ENGLISH_LABEL
    if lower in ROMANIZED_HINDI_WORDS:
        return HINDI_LABEL
    if re.fullmatch(r"[A-Za-z0-9']+", token):
        return ENGLISH_LABEL
    return None


def weighted_word_spans(text: str, start_sec: float, end_sec: float) -> list[dict[str, object]]:
    tokens = tokenize_text(text)
    words = []
    for token in tokens:
        language = classify_token_language(token)
        if language is None:
            continue
        weight = max(1.0, min(12.0, len(token)))
        words.append({"token": token, "language": language, "weight": weight})

    if not words:
        return []

    total_weight = sum(item["weight"] for item in words)
    duration = max(0.0, end_sec - start_sec)
    cursor = start_sec
    spans = []

    for index, item in enumerate(words):
        if index == len(words) - 1:
            word_end = end_sec
        else:
            word_duration = duration * (item["weight"] / total_weight)
            word_end = cursor + word_duration
        spans.append(
            {
                "token": item["token"],
                "language": item["language"],
                "start_sec": cursor,
                "end_sec": max(cursor, word_end),
            }
        )
        cursor = word_end

    return spans


def labels_for_clip(
    word_spans: list[dict[str, object]],
    clip_start: float,
    clip_end: float,
    frame_hz: int,
) -> tuple[list[int], list[int], int, float]:
    total_frames = max(1, int(round((clip_end - clip_start) * frame_hz)))
    frame_labels = [IGNORE_LABEL] * total_frames

    for span in word_spans:
        overlap_start = max(clip_start, float(span["start_sec"]))
        overlap_end = min(clip_end, float(span["end_sec"]))
        if overlap_end <= overlap_start:
            continue

        frame_start = max(0, int((overlap_start - clip_start) * frame_hz))
        frame_end = min(total_frames, max(frame_start + 1, int((overlap_end - clip_start) * frame_hz)))
        for frame_index in range(frame_start, frame_end):
            frame_labels[frame_index] = int(span["language"])

    valid_labels = [label for label in frame_labels if label != IGNORE_LABEL]
    if not valid_labels:
        frame_labels = [ENGLISH_LABEL] * total_frames
        valid_labels = frame_labels

    majority_label = Counter(valid_labels).most_common(1)[0][0]
    for frame_index, label in enumerate(frame_labels):
        if label == IGNORE_LABEL:
            frame_labels[frame_index] = majority_label

    switch_labels = [0] * total_frames
    for frame_index in range(1, total_frames):
        if frame_labels[frame_index] != frame_labels[frame_index - 1]:
            switch_labels[frame_index] = 1

    hindi_ratio = sum(1 for label in frame_labels if label == HINDI_LABEL) / max(1, len(frame_labels))
    return frame_labels, switch_labels, majority_label, hindi_ratio


def write_jsonl(path: str, rows: list[dict]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def save_clip(
    waveform: torch.Tensor,
    sample_rate: int,
    start_sec: float,
    end_sec: float,
    output_path: str,
) -> None:
    start_sample = int(round(start_sec * sample_rate))
    end_sample = int(round(end_sec * sample_rate))
    clip = waveform[:, start_sample:end_sample]
    save_audio(output_path, clip, sample_rate)


def add_row(
    rows: list[dict],
    label_histogram: Counter,
    waveform: torch.Tensor,
    sample_rate: int,
    clips_dir: str,
    clip_name: str,
    clip_start: float,
    clip_end: float,
    word_spans: list[dict[str, object]],
    frame_hz: int,
    source_segment_index: int,
    source_text: str,
    force_hindi_utterance: bool = False,
) -> tuple[bool, bool]:
    frame_labels, switch_labels, utterance_label, hindi_ratio = labels_for_clip(
        word_spans=word_spans,
        clip_start=clip_start,
        clip_end=clip_end,
        frame_hz=frame_hz,
    )
    if force_hindi_utterance and hindi_ratio > 0.0:
        utterance_label = HINDI_LABEL

    clip_path = os.path.join(clips_dir, clip_name)
    save_clip(waveform, sample_rate, clip_start, clip_end, clip_path)

    label_histogram.update(frame_labels)
    rows.append(
        {
            "audio_path": clip_path,
            "frame_labels": frame_labels,
            "switch_labels": switch_labels,
            "utterance_label": utterance_label,
            "segment_start_sec": clip_start,
            "segment_end_sec": clip_end,
            "source_segment_index": source_segment_index,
            "source_text": source_text,
            "hindi_ratio": hindi_ratio,
            "focused_minor_clip": force_hindi_utterance,
        }
    )
    return len(set(frame_labels)) > 1, hindi_ratio > 0.0


def build_rows(
    transcript: dict,
    waveform: torch.Tensor,
    sample_rate: int,
    clips_dir: str,
    clip_seconds: float,
    hop_seconds: float,
    frame_hz: int,
    focus_seconds: float,
) -> tuple[list[dict], dict[str, object]]:
    rows = []
    label_histogram = Counter()
    mixed_clips = 0
    focused_examples = 0
    hindi_centered_examples = 0

    for segment_index, segment in enumerate(transcript["segments"]):
        segment_start = float(segment["start_sec"])
        segment_end = float(segment["end_sec"])
        word_spans = weighted_word_spans(segment["text"], segment_start, segment_end)

        clip_index = 0
        clip_start = segment_start
        while clip_start < segment_end - 1e-6:
            clip_end = min(segment_end, clip_start + clip_seconds)
            relative_end = clip_end - clip_start
            if relative_end < min(2.0, clip_seconds):
                break

            is_mixed, has_hindi = add_row(
                rows=rows,
                label_histogram=label_histogram,
                waveform=waveform,
                sample_rate=sample_rate,
                clips_dir=clips_dir,
                clip_name=f"segment_{segment_index:02d}_clip_{clip_index:02d}.wav",
                clip_start=clip_start,
                clip_end=clip_end,
                word_spans=word_spans,
                frame_hz=frame_hz,
                source_segment_index=segment_index,
                source_text=segment["text"],
            )
            if is_mixed:
                mixed_clips += 1
            if has_hindi:
                hindi_centered_examples += 1

            clip_index += 1
            clip_start += hop_seconds

        hindi_spans = [span for span in word_spans if int(span["language"]) == HINDI_LABEL]
        for focus_index, span in enumerate(hindi_spans):
            midpoint = 0.5 * (float(span["start_sec"]) + float(span["end_sec"]))
            focus_start = max(segment_start, midpoint - (focus_seconds / 2.0))
            focus_end = min(segment_end, focus_start + focus_seconds)
            focus_start = max(segment_start, focus_end - focus_seconds)
            if focus_end - focus_start < min(1.5, focus_seconds):
                continue

            is_mixed, has_hindi = add_row(
                rows=rows,
                label_histogram=label_histogram,
                waveform=waveform,
                sample_rate=sample_rate,
                clips_dir=clips_dir,
                clip_name=f"segment_{segment_index:02d}_focus_{focus_index:02d}.wav",
                clip_start=focus_start,
                clip_end=focus_end,
                word_spans=word_spans,
                frame_hz=frame_hz,
                source_segment_index=segment_index,
                source_text=segment["text"],
                force_hindi_utterance=True,
            )
            focused_examples += 1
            if is_mixed:
                mixed_clips += 1
            if has_hindi:
                hindi_centered_examples += 1

    stats = {
        "num_examples": len(rows),
        "english_frames": int(label_histogram[ENGLISH_LABEL]),
        "hindi_frames": int(label_histogram[HINDI_LABEL]),
        "mixed_clips": mixed_clips,
        "focused_examples": focused_examples,
        "clips_with_hindi_frames": hindi_centered_examples,
    }
    total_labeled = stats["english_frames"] + stats["hindi_frames"]
    stats["hindi_frame_ratio"] = 0.0 if total_labeled == 0 else stats["hindi_frames"] / total_labeled
    return rows, stats


def split_rows(rows: list[dict], val_ratio: float) -> tuple[list[dict], list[dict]]:
    if not rows:
        return [], []

    val_count = max(1, int(round(len(rows) * val_ratio)))
    if val_count >= len(rows):
        val_count = max(1, len(rows) // 5)

    train_rows = rows[:-val_count] if val_count < len(rows) else rows
    val_rows = rows[-val_count:] if val_count < len(rows) else rows[:]
    return train_rows, val_rows


def main():
    parser = argparse.ArgumentParser(description="Generate weak-label LID manifests from a transcripted audio segment.")
    parser.add_argument("--input-audio", default="data/original_segment.wav")
    parser.add_argument("--transcript-json", default="outputs/modi_run/transcript.json")
    parser.add_argument("--clips-dir", default="manifests/lid_clips")
    parser.add_argument("--train-manifest", default="manifests/lid_train.jsonl")
    parser.add_argument("--val-manifest", default="manifests/lid_val.jsonl")
    parser.add_argument("--stats-out", default="manifests/lid_manifest_stats.json")
    parser.add_argument("--clip-seconds", type=float, default=10.0)
    parser.add_argument("--hop-seconds", type=float, default=10.0)
    parser.add_argument("--focus-seconds", type=float, default=2.5)
    parser.add_argument("--frame-hz", type=int, default=100)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    args = parser.parse_args()

    transcript = read_json(args.transcript_json)
    waveform, sample_rate = load_audio(args.input_audio, target_sample_rate=16000, mono=True)
    os.makedirs(args.clips_dir, exist_ok=True)

    rows, stats = build_rows(
        transcript=transcript,
        waveform=waveform,
        sample_rate=sample_rate,
        clips_dir=args.clips_dir,
        clip_seconds=args.clip_seconds,
        hop_seconds=args.hop_seconds,
        focus_seconds=args.focus_seconds,
        frame_hz=args.frame_hz,
    )
    train_rows, val_rows = split_rows(rows, args.val_ratio)
    write_jsonl(args.train_manifest, train_rows)
    write_jsonl(args.val_manifest, val_rows)

    stats.update(
        {
            "train_examples": len(train_rows),
            "val_examples": len(val_rows),
            "input_audio": args.input_audio,
            "transcript_json": args.transcript_json,
            "clip_seconds": args.clip_seconds,
            "hop_seconds": args.hop_seconds,
            "focus_seconds": args.focus_seconds,
            "frame_hz": args.frame_hz,
        }
    )

    warning = None
    if stats["hindi_frame_ratio"] < 0.05:
        warning = (
            "This segment appears overwhelmingly English according to the weak labels. "
            "It is unlikely to satisfy the assignment's English-vs-Hindi frame-level LID requirement without additional Hindi or code-switched audio."
        )
        stats["warning"] = warning

    os.makedirs(os.path.dirname(args.stats_out) or ".", exist_ok=True)
    with open(args.stats_out, "w", encoding="utf-8") as handle:
        json.dump(stats, handle, ensure_ascii=False, indent=2)

    print(json.dumps(stats, ensure_ascii=False, indent=2))
    if warning:
        print(f"\nWARNING: {warning}")


if __name__ == "__main__":
    main()

import argparse
import json
import os
import sys

import torch


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from scripts.generate_lid_manifests import ENGLISH_LABEL, HINDI_LABEL
from utils.audio_utils import load_audio, save_audio


def _read_jsonl(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _write_jsonl(path: str, rows: list[dict]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _select_rows(rows: list[dict], label: int) -> list[dict]:
    return [row for row in rows if int(row.get("utterance_label", -1)) == label]


def _clip_waveform(path: str, sample_rate: int, seconds: float) -> torch.Tensor:
    waveform, _ = load_audio(path, target_sample_rate=sample_rate, mono=True)
    samples = int(round(seconds * sample_rate))
    if waveform.size(-1) >= samples:
        return waveform[:, :samples]
    return torch.nn.functional.pad(waveform, (0, samples - waveform.size(-1)))


def _build_mixed_rows(
    english_rows: list[dict],
    hindi_rows: list[dict],
    output_dir: str,
    count: int,
    sample_rate: int,
    segment_seconds: float,
    frame_hz: int,
    prefix: str,
) -> list[dict]:
    os.makedirs(output_dir, exist_ok=True)
    rows = []
    frame_count_per_segment = max(1, int(round(segment_seconds * frame_hz)))

    for index in range(count):
        starts_with_hindi = index % 2 == 1
        labels = [HINDI_LABEL, ENGLISH_LABEL, HINDI_LABEL, ENGLISH_LABEL] if starts_with_hindi else [
            ENGLISH_LABEL,
            HINDI_LABEL,
            ENGLISH_LABEL,
            HINDI_LABEL,
        ]
        chunks = []
        frame_labels = []
        source_paths = []
        english_offset = (index * 2) % len(english_rows)
        hindi_offset = (index * 2) % len(hindi_rows)

        for segment_index, label in enumerate(labels):
            if label == ENGLISH_LABEL:
                row = english_rows[(english_offset + segment_index) % len(english_rows)]
            else:
                row = hindi_rows[(hindi_offset + segment_index) % len(hindi_rows)]
            chunks.append(_clip_waveform(row["audio_path"], sample_rate, segment_seconds))
            frame_labels.extend([label] * frame_count_per_segment)
            source_paths.append(row["audio_path"])

        waveform = torch.cat(chunks, dim=-1)
        output_path = os.path.join(output_dir, f"{prefix}_{index:04d}.wav")
        save_audio(output_path, waveform, sample_rate)
        switch_labels = [0] * len(frame_labels)
        for frame_index in range(1, len(frame_labels)):
            switch_labels[frame_index] = int(frame_labels[frame_index] != frame_labels[frame_index - 1])

        rows.append(
            {
                "audio_path": output_path,
                "frame_labels": frame_labels,
                "switch_labels": switch_labels,
                "utterance_label": labels[0],
                "segment_start_sec": 0.0,
                "segment_end_sec": round(len(labels) * segment_seconds, 3),
                "source_segment_index": index,
                "source_text": "synthetic English-Hindi switch clip",
                "hindi_ratio": sum(1 for label in frame_labels if label == HINDI_LABEL) / len(frame_labels),
                "source_dataset": "synthetic_codeswitch",
                "source_audio_paths": source_paths,
            }
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description="Augment LID manifests with synthetic English-Hindi mixed clips.")
    parser.add_argument("--base-train", default="manifests/lid_train_augmented.jsonl")
    parser.add_argument("--base-val", default="manifests/lid_val_augmented.jsonl")
    parser.add_argument("--output-train", default="manifests/lid_train_codeswitch.jsonl")
    parser.add_argument("--output-val", default="manifests/lid_val_codeswitch.jsonl")
    parser.add_argument("--clips-dir", default="manifests/codeswitch_lid_clips")
    parser.add_argument("--train-count", type=int, default=240)
    parser.add_argument("--val-count", type=int, default=60)
    parser.add_argument("--sample-rate", type=int, default=16000)
    parser.add_argument("--segment-seconds", type=float, default=1.5)
    parser.add_argument("--frame-hz", type=int, default=100)
    parser.add_argument("--stats-out", default="manifests/codeswitch_lid_stats.json")
    args = parser.parse_args()

    train_rows = _read_jsonl(args.base_train)
    val_rows = _read_jsonl(args.base_val)
    train_english = _select_rows(train_rows, ENGLISH_LABEL)
    train_hindi = _select_rows(train_rows, HINDI_LABEL)
    val_english = _select_rows(val_rows, ENGLISH_LABEL)
    val_hindi = _select_rows(val_rows, HINDI_LABEL)

    mixed_train = _build_mixed_rows(
        english_rows=train_english,
        hindi_rows=train_hindi,
        output_dir=args.clips_dir,
        count=args.train_count,
        sample_rate=args.sample_rate,
        segment_seconds=args.segment_seconds,
        frame_hz=args.frame_hz,
        prefix="train_mix",
    )
    mixed_val = _build_mixed_rows(
        english_rows=val_english,
        hindi_rows=val_hindi,
        output_dir=args.clips_dir,
        count=args.val_count,
        sample_rate=args.sample_rate,
        segment_seconds=args.segment_seconds,
        frame_hz=args.frame_hz,
        prefix="val_mix",
    )

    _write_jsonl(args.output_train, train_rows + mixed_train)
    _write_jsonl(args.output_val, val_rows + mixed_val)
    stats = {
        "base_train_examples": len(train_rows),
        "base_val_examples": len(val_rows),
        "mixed_train_examples": len(mixed_train),
        "mixed_val_examples": len(mixed_val),
        "output_train_examples": len(train_rows) + len(mixed_train),
        "output_val_examples": len(val_rows) + len(mixed_val),
        "segment_seconds": args.segment_seconds,
        "segments_per_mixed_clip": 4,
    }
    os.makedirs(os.path.dirname(args.stats_out) or ".", exist_ok=True)
    with open(args.stats_out, "w", encoding="utf-8") as handle:
        json.dump(stats, handle, indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()

import argparse
import json
import os
import sys

import torch


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from models.lid_model import MultiHeadLIDModel
from pipeline import run_lid
from utils.audio_utils import load_audio, save_audio
from utils.metrics import switch_boundary_precision


ENGLISH_LABEL = 0
HINDI_LABEL = 1


def _read_jsonl(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _select_rows(rows: list[dict], label: int, count: int) -> list[dict]:
    selected = [row for row in rows if int(row.get("utterance_label", -1)) == label]
    if len(selected) < count:
        raise ValueError(f"Need {count} rows with label={label}, found {len(selected)} in manifest.")
    return selected[:count]


def _boundary_confusion(reference: list[float], predicted: list[float], tolerance_seconds: float) -> dict[str, int]:
    matched_reference: set[int] = set()
    true_positive = 0
    for prediction in predicted:
        best_index = None
        best_distance = tolerance_seconds
        for index, boundary in enumerate(reference):
            if index in matched_reference:
                continue
            distance = abs(prediction - boundary)
            if distance <= best_distance:
                best_index = index
                best_distance = distance
        if best_index is not None:
            true_positive += 1
            matched_reference.add(best_index)

    false_positive = len(predicted) - true_positive
    false_negative = len(reference) - true_positive
    return {
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
    }


def _build_segments(
    english_rows: list[dict],
    hindi_rows: list[dict],
    pairs: int,
    sample_rate: int,
) -> tuple[torch.Tensor, list[dict], list[float]]:
    chunks = []
    transcript_segments = []
    reference_boundaries = []
    cursor = 0.0

    ordered_rows = []
    for index in range(pairs):
        ordered_rows.append((ENGLISH_LABEL, english_rows[index]))
        ordered_rows.append((HINDI_LABEL, hindi_rows[index]))

    for index, (label, row) in enumerate(ordered_rows):
        waveform, current_sample_rate = load_audio(row["audio_path"], target_sample_rate=sample_rate, mono=True)
        duration = waveform.size(-1) / float(current_sample_rate)
        chunks.append(waveform)
        text = "english speech segment" if label == ENGLISH_LABEL else "हिंदी भाषण खंड"
        transcript_segments.append(
            {
                "start_sec": round(cursor, 3),
                "end_sec": round(cursor + duration, 3),
                "text": text,
                "language": "english" if label == ENGLISH_LABEL else "hindi",
                "source_audio": row["audio_path"],
            }
        )
        cursor += duration
        if index < len(ordered_rows) - 1:
            reference_boundaries.append(round(cursor, 3))

    return torch.cat(chunks, dim=-1), transcript_segments, reference_boundaries


def main():
    parser = argparse.ArgumentParser(description="Build and evaluate a small synthetic English-Hindi switch test clip.")
    parser.add_argument("--manifest", default="manifests/lid_val_augmented.jsonl")
    parser.add_argument("--lid-checkpoint", default="checkpoints/lid_model.pt")
    parser.add_argument("--pairs", type=int, default=8)
    parser.add_argument("--sample-rate", type=int, default=16000)
    parser.add_argument("--output-audio", default="outputs/codeswitch_eval/codeswitch_eval.wav")
    parser.add_argument("--output-transcript", default="outputs/codeswitch_eval/codeswitch_eval_transcript.json")
    parser.add_argument("--output-boundaries", default="outputs/codeswitch_eval/reference_boundaries.json")
    parser.add_argument("--output-summary", default="outputs/codeswitch_eval/codeswitch_lid_summary.json")
    parser.add_argument("--tolerance-ms", type=float, default=200.0)
    args = parser.parse_args()

    rows = _read_jsonl(args.manifest)
    english_rows = _select_rows(rows, ENGLISH_LABEL, args.pairs)
    hindi_rows = _select_rows(rows, HINDI_LABEL, args.pairs)
    waveform, transcript_segments, reference_boundaries = _build_segments(
        english_rows=english_rows,
        hindi_rows=hindi_rows,
        pairs=args.pairs,
        sample_rate=args.sample_rate,
    )

    save_audio(args.output_audio, waveform, args.sample_rate)
    os.makedirs(os.path.dirname(args.output_transcript) or ".", exist_ok=True)
    with open(args.output_transcript, "w", encoding="utf-8") as handle:
        json.dump(
            {
                "text": " ".join(segment["text"] for segment in transcript_segments),
                "segments": transcript_segments,
            },
            handle,
            ensure_ascii=False,
            indent=2,
        )

    os.makedirs(os.path.dirname(args.output_boundaries) or ".", exist_ok=True)
    with open(args.output_boundaries, "w", encoding="utf-8") as handle:
        json.dump({"boundaries": reference_boundaries}, handle, indent=2)

    lid_summary = run_lid(waveform, args.sample_rate, lid_checkpoint=args.lid_checkpoint)
    predicted_boundaries = [float(item) for item in lid_summary.get("switch_boundaries_sec", [])]
    tolerance_seconds = args.tolerance_ms / 1000.0
    metrics = {
        "switch_precision_200ms": switch_boundary_precision(reference_boundaries, predicted_boundaries, args.tolerance_ms),
        "boundary_confusion": _boundary_confusion(reference_boundaries, predicted_boundaries, tolerance_seconds),
        "reference_boundary_count": len(reference_boundaries),
        "predicted_boundary_count": len(predicted_boundaries),
    }
    payload = {
        "audio": args.output_audio,
        "transcript": args.output_transcript,
        "reference_boundaries": args.output_boundaries,
        "lid": lid_summary,
        "metrics": metrics,
    }
    os.makedirs(os.path.dirname(args.output_summary) or ".", exist_ok=True)
    with open(args.output_summary, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

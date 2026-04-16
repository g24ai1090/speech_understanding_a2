import argparse
import json
import os
import sys


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from utils.audio_utils import load_audio, save_audio, segment_audio


BONA_FIDE_LABEL = 0
SPOOF_LABEL = 1


def _write_jsonl(path: str, rows: list[dict]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _collect_rows(
    audio_path: str,
    label: int,
    source_name: str,
    clips_dir: str,
    clip_seconds: float,
    hop_seconds: float,
    sample_rate: int,
    max_clips: int | None = None,
) -> list[dict]:
    waveform, _ = load_audio(audio_path, target_sample_rate=sample_rate, mono=True)
    rows: list[dict] = []

    for clip_index, (start_sample, clip) in enumerate(
        segment_audio(waveform, sample_rate, window_seconds=clip_seconds, hop_seconds=hop_seconds)
    ):
        if max_clips is not None and clip_index >= max_clips:
            break

        duration_sec = clip.size(-1) / float(sample_rate)
        if duration_sec < min(1.0, clip_seconds):
            continue

        start_sec = start_sample / float(sample_rate)
        end_sec = start_sec + duration_sec
        clip_name = f"{source_name}_{clip_index:03d}.wav"
        clip_path = os.path.join(clips_dir, clip_name)
        save_audio(clip_path, clip, sample_rate)
        rows.append(
            {
                "audio_path": clip_path,
                "label": label,
                "source_audio": audio_path,
                "source_type": source_name,
                "start_sec": round(start_sec, 3),
                "end_sec": round(end_sec, 3),
            }
        )
    return rows


def _stratified_split(rows: list[dict], val_ratio: float) -> tuple[list[dict], list[dict]]:
    by_label: dict[int, list[dict]] = {}
    for row in rows:
        by_label.setdefault(int(row["label"]), []).append(row)

    train_rows: list[dict] = []
    val_rows: list[dict] = []
    for label_rows in by_label.values():
        val_count = max(1, int(round(len(label_rows) * val_ratio)))
        if val_count >= len(label_rows):
            val_count = max(1, len(label_rows) // 3)
        train_rows.extend(label_rows[:-val_count] if val_count < len(label_rows) else label_rows)
        val_rows.extend(label_rows[-val_count:] if val_count < len(label_rows) else label_rows[:])
    return train_rows, val_rows


def _balance_classes(rows: list[dict]) -> list[dict]:
    by_label: dict[int, list[dict]] = {}
    for row in rows:
        by_label.setdefault(int(row["label"]), []).append(row)
    if len(by_label) < 2:
        return rows

    target_count = min(len(label_rows) for label_rows in by_label.values())
    balanced: list[dict] = []
    for label in sorted(by_label):
        balanced.extend(by_label[label][:target_count])
    return balanced


def main():
    parser = argparse.ArgumentParser(description="Generate bona fide/spoof manifests from real and synthesized audio.")
    parser.add_argument("--bona-fide-audio", default="data/student_voice_ref.wav")
    parser.add_argument("--spoof-audio", default="data/output_LRL_cloned.wav")
    parser.add_argument("--clips-dir", default="manifests/spoof_clips")
    parser.add_argument("--train-manifest", default="manifests/spoof_train.jsonl")
    parser.add_argument("--val-manifest", default="manifests/spoof_val.jsonl")
    parser.add_argument("--stats-out", default="manifests/spoof_manifest_stats.json")
    parser.add_argument("--clip-seconds", type=float, default=5.0)
    parser.add_argument("--hop-seconds", type=float, default=2.5)
    parser.add_argument("--sample-rate", type=int, default=16000)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--max-clips-per-source", type=int, default=None)
    parser.add_argument("--balance-classes", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    os.makedirs(args.clips_dir, exist_ok=True)
    bona_fide_rows = _collect_rows(
        audio_path=args.bona_fide_audio,
        label=BONA_FIDE_LABEL,
        source_name="bona_fide",
        clips_dir=args.clips_dir,
        clip_seconds=args.clip_seconds,
        hop_seconds=args.hop_seconds,
        sample_rate=args.sample_rate,
        max_clips=args.max_clips_per_source,
    )
    spoof_rows = _collect_rows(
        audio_path=args.spoof_audio,
        label=SPOOF_LABEL,
        source_name="spoof",
        clips_dir=args.clips_dir,
        clip_seconds=args.clip_seconds,
        hop_seconds=args.hop_seconds,
        sample_rate=args.sample_rate,
        max_clips=args.max_clips_per_source,
    )

    rows = bona_fide_rows + spoof_rows
    if args.balance_classes:
        rows = _balance_classes(rows)
    train_rows, val_rows = _stratified_split(rows, args.val_ratio)
    _write_jsonl(args.train_manifest, train_rows)
    _write_jsonl(args.val_manifest, val_rows)

    stats = {
        "num_examples": len(rows),
        "train_examples": len(train_rows),
        "val_examples": len(val_rows),
        "bona_fide_examples": len(bona_fide_rows),
        "spoof_examples": len(spoof_rows),
        "balanced_examples": len(rows),
        "balance_classes": args.balance_classes,
        "clip_seconds": args.clip_seconds,
        "hop_seconds": args.hop_seconds,
        "sample_rate": args.sample_rate,
        "bona_fide_audio": args.bona_fide_audio,
        "spoof_audio": args.spoof_audio,
    }

    os.makedirs(os.path.dirname(args.stats_out) or ".", exist_ok=True)
    with open(args.stats_out, "w", encoding="utf-8") as handle:
        json.dump(stats, handle, ensure_ascii=False, indent=2)
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

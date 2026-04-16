import argparse
import glob
import json
import os
import sys
from itertools import islice

import torch
import torchaudio


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from scripts.generate_lid_manifests import HINDI_LABEL
from utils.audio_utils import normalize_waveform, save_audio


def _read_jsonl(path: str) -> list[dict]:
    if not path or not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _write_jsonl(path: str, rows: list[dict]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _load_hf_dataset(
    dataset_name: str,
    config: str,
    split: str,
    token: str | None,
    streaming: bool,
    cache_dir: str,
):
    try:
        from datasets import load_dataset
    except ImportError as error:
        raise RuntimeError(
            "The Hugging Face 'datasets' package is required. Install dependencies with "
            "`venv/bin/pip install -r requirements.txt`."
        ) from error

    if os.path.isdir(dataset_name):
        materialized_files = _materialized_local_parquet_files(dataset_name, split)
        if not materialized_files:
            raise RuntimeError(
                f"No materialized parquet files were found for split '{split}' under {dataset_name}. "
                f"Pull at least one shard, for example: `git -C {dataset_name} lfs pull --include=\"data/{split}-00000-*\"`."
            )
        return load_dataset(
            "parquet",
            data_files=materialized_files,
            split="train",
            streaming=streaming,
            cache_dir=cache_dir,
        )

    kwargs = {"split": split, "streaming": streaming, "cache_dir": cache_dir}
    if token:
        kwargs["token"] = token
    return load_dataset(dataset_name, config, **kwargs)


def _is_lfs_pointer(path: str) -> bool:
    try:
        if os.path.getsize(path) > 1024:
            return False
        with open(path, "rb") as handle:
            header = handle.read(128)
    except OSError:
        return False
    return header.startswith(b"version https://git-lfs.github.com/spec/v1")


def _materialized_local_parquet_files(dataset_name: str, split: str) -> list[str]:
    data_dir = os.path.join(dataset_name, "data")
    if not os.path.isdir(data_dir):
        return []

    patterns = [
        os.path.join(data_dir, f"{split}-*.parquet"),
        os.path.join(data_dir, f"{split.lower()}-*.parquet"),
    ]
    candidates: list[str] = []
    for pattern in patterns:
        candidates.extend(glob.glob(pattern))

    return sorted(path for path in candidates if not _is_lfs_pointer(path))


def _audio_dict_to_waveform(audio_value: object, target_sample_rate: int) -> tuple[torch.Tensor, int]:
    if hasattr(audio_value, "get_all_samples"):
        samples = audio_value.get_all_samples()
        waveform = samples.data.float()
        sample_rate = int(samples.sample_rate)
        if waveform.ndim == 1:
            waveform = waveform.unsqueeze(0)
        if waveform.size(0) > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        if sample_rate != target_sample_rate:
            waveform = torchaudio.functional.resample(waveform, sample_rate, target_sample_rate)
            sample_rate = target_sample_rate
        return normalize_waveform(waveform), sample_rate

    if not isinstance(audio_value, dict) or audio_value.get("array") is None:
        raise ValueError(
            "Expected a decoded Hugging Face Audio dictionary with an 'array' field "
            "or a torchcodec AudioDecoder object."
        )

    array = audio_value["array"]
    sample_rate = int(audio_value.get("sampling_rate") or target_sample_rate)
    waveform = torch.as_tensor(array, dtype=torch.float32)
    if waveform.ndim == 1:
        waveform = waveform.unsqueeze(0)
    else:
        waveform = waveform.transpose(0, 1).contiguous()

    if waveform.size(0) > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    if sample_rate != target_sample_rate:
        waveform = torchaudio.functional.resample(waveform, sample_rate, target_sample_rate)
        sample_rate = target_sample_rate
    return normalize_waveform(waveform), sample_rate


def _trim_or_skip(
    waveform: torch.Tensor,
    sample_rate: int,
    clip_seconds: float,
    min_seconds: float,
) -> torch.Tensor | None:
    min_samples = int(round(min_seconds * sample_rate))
    max_samples = int(round(clip_seconds * sample_rate))
    if waveform.size(-1) < min_samples:
        return None
    return waveform[:, :max_samples]


def _frame_labels(duration_seconds: float, frame_hz: int) -> tuple[list[int], list[int]]:
    frame_count = max(1, int(round(duration_seconds * frame_hz)))
    return [HINDI_LABEL] * frame_count, [0] * frame_count


def _build_hindi_rows(
    dataset,
    clips_dir: str,
    split_name: str,
    max_examples: int,
    sample_rate: int,
    clip_seconds: float,
    min_seconds: float,
    frame_hz: int,
    audio_field: str,
    text_field: str,
) -> list[dict]:
    os.makedirs(clips_dir, exist_ok=True)
    rows: list[dict] = []

    for source_index, example in enumerate(islice(dataset, max_examples)):
        if audio_field not in example:
            raise KeyError(f"Dataset row does not contain audio field '{audio_field}'. Available keys: {sorted(example)}")

        waveform, current_sample_rate = _audio_dict_to_waveform(example[audio_field], target_sample_rate=sample_rate)
        waveform = _trim_or_skip(waveform, current_sample_rate, clip_seconds=clip_seconds, min_seconds=min_seconds)
        if waveform is None:
            continue

        duration_seconds = waveform.size(-1) / float(current_sample_rate)
        clip_path = os.path.join(clips_dir, f"kathbath_{split_name}_{source_index:05d}.wav")
        save_audio(clip_path, waveform, current_sample_rate)
        frame_labels, switch_labels = _frame_labels(duration_seconds, frame_hz=frame_hz)
        rows.append(
            {
                "audio_path": clip_path,
                "frame_labels": frame_labels,
                "switch_labels": switch_labels,
                "utterance_label": HINDI_LABEL,
                "segment_start_sec": 0.0,
                "segment_end_sec": round(duration_seconds, 3),
                "source_segment_index": source_index,
                "source_text": str(example.get(text_field, "")),
                "hindi_ratio": 1.0,
                "source_dataset": "external_hindi_lid",
                "source_split": split_name,
            }
        )

    return rows


def _split_rows(rows: list[dict], val_ratio: float) -> tuple[list[dict], list[dict]]:
    if not rows:
        return [], []
    val_count = max(1, int(round(len(rows) * val_ratio)))
    if val_count >= len(rows):
        val_count = max(1, len(rows) // 5)
    return rows[:-val_count], rows[-val_count:]


def main():
    parser = argparse.ArgumentParser(description="Create Hindi LID rows from AI4Bharat Kathbath.")
    parser.add_argument("--dataset-name", default="ai4bharat/Kathbath")
    parser.add_argument("--config", default="hindi")
    parser.add_argument("--split", default="train")
    parser.add_argument("--streaming", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--token", default=os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN"))
    parser.add_argument("--max-examples", type=int, default=300)
    parser.add_argument("--clips-dir", default="manifests/kathbath_lid_clips")
    parser.add_argument("--output-train", default="manifests/lid_train_augmented.jsonl")
    parser.add_argument("--output-val", default="manifests/lid_val_augmented.jsonl")
    parser.add_argument("--stats-out", default="manifests/kathbath_lid_stats.json")
    parser.add_argument("--cache-dir", default="outputs/hf_datasets_cache")
    parser.add_argument("--existing-train", default="manifests/lid_train.jsonl")
    parser.add_argument("--existing-val", default="manifests/lid_val.jsonl")
    parser.add_argument("--no-merge-existing", action="store_true")
    parser.add_argument("--sample-rate", type=int, default=16000)
    parser.add_argument("--clip-seconds", type=float, default=3.0)
    parser.add_argument("--min-seconds", type=float, default=1.0)
    parser.add_argument("--frame-hz", type=int, default=100)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--audio-field", default="audio_filepath")
    parser.add_argument("--text-field", default="text")
    args = parser.parse_args()

    dataset = _load_hf_dataset(
        dataset_name=args.dataset_name,
        config=args.config,
        split=args.split,
        token=args.token,
        streaming=args.streaming,
        cache_dir=args.cache_dir,
    )
    hindi_rows = _build_hindi_rows(
        dataset=dataset,
        clips_dir=args.clips_dir,
        split_name=args.split.replace("/", "_"),
        max_examples=args.max_examples,
        sample_rate=args.sample_rate,
        clip_seconds=args.clip_seconds,
        min_seconds=args.min_seconds,
        frame_hz=args.frame_hz,
        audio_field=args.audio_field,
        text_field=args.text_field,
    )
    hindi_train, hindi_val = _split_rows(hindi_rows, val_ratio=args.val_ratio)

    if args.no_merge_existing:
        train_rows = hindi_train
        val_rows = hindi_val
    else:
        train_rows = _read_jsonl(args.existing_train) + hindi_train
        val_rows = _read_jsonl(args.existing_val) + hindi_val

    _write_jsonl(args.output_train, train_rows)
    _write_jsonl(args.output_val, val_rows)

    stats = {
        "dataset_name": args.dataset_name,
        "config": args.config,
        "split": args.split,
        "requested_hindi_examples": args.max_examples,
        "imported_hindi_examples": len(hindi_rows),
        "train_examples": len(train_rows),
        "val_examples": len(val_rows),
        "hindi_train_added": len(hindi_train),
        "hindi_val_added": len(hindi_val),
        "merged_existing": not args.no_merge_existing,
        "output_train": args.output_train,
        "output_val": args.output_val,
    }
    os.makedirs(os.path.dirname(args.stats_out) or ".", exist_ok=True)
    with open(args.stats_out, "w", encoding="utf-8") as handle:
        json.dump(stats, handle, ensure_ascii=False, indent=2)
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

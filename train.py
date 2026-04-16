import argparse
import json
import os

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from models.anti_spoof import AntiSpoofCM
from models.lid_model import MultiHeadLIDModel, compute_lid_loss, predict_frame_labels
from models.speaker_encoder import SpeakerEncoder
from models.tts_model import SimpleConditionedTTS, build_symbol_table, fit_token_durations, text_to_tensor
from utils.audio_utils import compute_lfcc, compute_log_mel, interpolate_1d, load_audio, spectral_subtraction
from utils.metrics import compute_eer, frame_f1_score
from utils.prosody import extract_pitch_and_energy


def _read_jsonl(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _read_text_reference(path: str) -> str:
    with open(path, "r", encoding="utf-8") as handle:
        if path.endswith(".json"):
            payload = json.load(handle)
            if isinstance(payload, dict):
                if isinstance(payload.get("text"), str):
                    return payload["text"]
                if isinstance(payload.get("segments"), list):
                    return " ".join(str(segment.get("text", "")).strip() for segment in payload["segments"]).strip()
            if isinstance(payload, list):
                return " ".join(str(item) for item in payload).strip()
            return str(payload)
        return handle.read().strip()


def _resolve_tts_examples(args) -> list[dict[str, str]]:
    if args.manifest:
        raw_examples = _read_jsonl(args.manifest)
    else:
        if not args.audio_path:
            raise ValueError("Provide --manifest or --audio-path for TTS training.")

        if args.text_json:
            with open(args.text_json, "r", encoding="utf-8") as handle:
                payload = json.load(handle)
            if isinstance(payload, dict) and isinstance(payload.get("segments"), list):
                raw_examples = []
                for segment in payload["segments"][: args.max_segments]:
                    text = str(segment.get("text", "")).strip()
                    if not text:
                        continue
                    raw_examples.append(
                        {
                            "audio_path": args.audio_path,
                            "text": text,
                            "start_sec": float(segment.get("start_sec", 0.0)),
                            "end_sec": float(segment.get("end_sec", 0.0)),
                        }
                    )
            else:
                text = _read_text_reference(args.text_json)
                raw_examples = [{"audio_path": args.audio_path, "text": text}]
        else:
            text = args.text
            if not text and args.text_path:
                text = _read_text_reference(args.text_path)
            if not text:
                raise ValueError("Provide one of --text, --text-path, or --text-json for TTS training.")
            raw_examples = [{"audio_path": args.audio_path, "text": text}]

    examples: list[dict[str, str]] = []
    for example in raw_examples:
        text = str(example.get("text", "")).strip()
        if not text and example.get("text_path"):
            text = _read_text_reference(str(example["text_path"]))
        if not text and example.get("text_json"):
            text = _read_text_reference(str(example["text_json"]))
        audio_path = str(example.get("audio_path", "")).strip()
        if audio_path and text:
            resolved_example = {"audio_path": audio_path, "text": text}
            if example.get("start_sec") is not None:
                resolved_example["start_sec"] = float(example["start_sec"])
            if example.get("end_sec") is not None:
                resolved_example["end_sec"] = float(example["end_sec"])
            examples.append(resolved_example)

    if not examples:
        raise ValueError("No valid TTS training examples were found.")
    return examples


def _balanced_class_weights(counts: list[int], device: torch.device) -> torch.Tensor:
    safe_counts = [max(1, int(count)) for count in counts]
    total = float(sum(safe_counts))
    num_classes = len(safe_counts)
    raw = [((total / (num_classes * count)) ** 0.5) for count in safe_counts]
    raw = [min(weight, 10.0) for weight in raw]
    mean_weight = sum(raw) / max(1, len(raw))
    normalized = [weight / mean_weight for weight in raw]
    return torch.tensor(normalized, dtype=torch.float32, device=device)


def _compute_lid_training_weights(manifest_path: str, device: torch.device) -> dict[str, torch.Tensor]:
    examples = _read_jsonl(manifest_path)
    frame_counts = [0, 0]
    utterance_counts = [0, 0]
    switch_counts = [0, 0]

    for example in examples:
        for label in example.get("frame_labels", []):
            if label in (0, 1):
                frame_counts[label] += 1
        utterance_label = example.get("utterance_label")
        if utterance_label in (0, 1):
            utterance_counts[utterance_label] += 1
        for label in example.get("switch_labels", []):
            if label in (0, 1):
                switch_counts[label] += 1

    return {
        "frame": _balanced_class_weights(frame_counts, device),
        "utterance": _balanced_class_weights(utterance_counts, device),
        "switch": _balanced_class_weights(switch_counts, device),
        "frame_counts": torch.tensor(frame_counts, dtype=torch.long),
        "utterance_counts": torch.tensor(utterance_counts, dtype=torch.long),
        "switch_counts": torch.tensor(switch_counts, dtype=torch.long),
        "use_utterance": min(utterance_counts) > 0,
        "use_switch": min(switch_counts) > 0,
    }


def _resample_labels(labels: list[int], target_length: int, pad_value: int = -100) -> torch.Tensor:
    if not labels:
        return torch.full((target_length,), pad_value, dtype=torch.long)
    source = torch.tensor(labels, dtype=torch.float32).view(1, 1, -1)
    resized = F.interpolate(source, size=target_length, mode="nearest").view(-1)
    return resized.to(torch.long)


class LIDDataset(Dataset):
    def __init__(self, manifest_path: str, denoise: bool = True):
        self.examples = _read_jsonl(manifest_path)
        self.denoise = denoise

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        example = self.examples[index]
        waveform, sample_rate = load_audio(example["audio_path"], target_sample_rate=16000, mono=True)
        if self.denoise:
            waveform = spectral_subtraction(waveform, sample_rate)
        features = compute_log_mel(waveform, sample_rate)
        frame_labels = _resample_labels(example.get("frame_labels", []), features.size(0))
        switch_labels = _resample_labels(example.get("switch_labels", []), features.size(0))
        utterance_label = torch.tensor(example["utterance_label"], dtype=torch.long)
        return {
            "features": features,
            "frame_labels": frame_labels,
            "switch_labels": switch_labels,
            "utterance_label": utterance_label,
        }


class AntiSpoofDataset(Dataset):
    def __init__(self, manifest_path: str):
        self.examples = _read_jsonl(manifest_path)

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        example = self.examples[index]
        waveform, sample_rate = load_audio(example["audio_path"], target_sample_rate=16000, mono=True)
        features = compute_lfcc(waveform, sample_rate)
        return {
            "features": features,
            "label": torch.tensor(example["label"], dtype=torch.long),
        }


def collate_lid(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    max_frames = max(item["features"].size(0) for item in batch)
    feature_dim = batch[0]["features"].size(1)

    features = torch.zeros(len(batch), max_frames, feature_dim)
    frame_labels = torch.full((len(batch), max_frames), -100, dtype=torch.long)
    switch_labels = torch.full((len(batch), max_frames), -100, dtype=torch.long)
    frame_mask = torch.zeros(len(batch), max_frames, dtype=torch.bool)
    utterance_labels = torch.stack([item["utterance_label"] for item in batch])

    for batch_index, item in enumerate(batch):
        length = item["features"].size(0)
        features[batch_index, :length] = item["features"]
        frame_labels[batch_index, :length] = item["frame_labels"]
        switch_labels[batch_index, :length] = item["switch_labels"]
        frame_mask[batch_index, :length] = True

    return {
        "features": features,
        "frame_labels": frame_labels,
        "switch_labels": switch_labels,
        "frame_mask": frame_mask,
        "utterance_labels": utterance_labels,
    }


def collate_antispoof(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    max_frames = max(item["features"].size(0) for item in batch)
    feature_dim = batch[0]["features"].size(1)
    features = torch.zeros(len(batch), max_frames, feature_dim)
    labels = torch.stack([item["label"] for item in batch])

    for batch_index, item in enumerate(batch):
        length = item["features"].size(0)
        features[batch_index, :length] = item["features"]

    return {"features": features, "labels": labels}


def _load_speaker_encoder(checkpoint_path: str | None = None) -> SpeakerEncoder:
    encoder = SpeakerEncoder()
    if checkpoint_path and os.path.exists(checkpoint_path):
        encoder.load_state_dict(torch.load(checkpoint_path, map_location="cpu"))
    encoder.eval()
    return encoder


def _extract_speaker_embedding(
    waveform: torch.Tensor,
    sample_rate: int,
    speaker_encoder: SpeakerEncoder,
) -> torch.Tensor:
    with torch.no_grad():
        mel = compute_log_mel(waveform, sample_rate).unsqueeze(0)
        return speaker_encoder(mel).squeeze(0)


def _prepare_tts_samples(
    examples: list[dict[str, str]],
    sample_rate: int,
    speaker_encoder: SpeakerEncoder,
) -> tuple[list[dict[str, torch.Tensor]], dict[str, int], int]:
    texts = [example["text"] for example in examples]
    symbol_table = build_symbol_table(texts)
    samples: list[dict[str, torch.Tensor]] = []
    total_frames = 0
    total_tokens = 0
    audio_cache: dict[str, tuple[torch.Tensor, int]] = {}

    for example in examples:
        audio_path = example["audio_path"]
        if audio_path not in audio_cache:
            audio_cache[audio_path] = load_audio(audio_path, target_sample_rate=sample_rate, mono=True)
        waveform, current_sample_rate = audio_cache[audio_path]

        start_sec = float(example.get("start_sec", 0.0))
        end_sec = float(example.get("end_sec", waveform.size(-1) / float(current_sample_rate)))
        start_sample = max(0, int(round(start_sec * current_sample_rate)))
        end_sample = min(waveform.size(-1), int(round(end_sec * current_sample_rate)))
        current_waveform = waveform[:, start_sample:end_sample]
        if current_waveform.size(-1) < current_sample_rate:
            continue

        target_mel = compute_log_mel(current_waveform, current_sample_rate)
        token_ids = text_to_tensor(example["text"], symbol_table)
        if token_ids.numel() == 0:
            continue

        pitch, energy = extract_pitch_and_energy(current_waveform, current_sample_rate)
        target_length = int(target_mel.size(0))
        durations = fit_token_durations(token_ids, target_length)
        speaker_embedding = _extract_speaker_embedding(current_waveform, current_sample_rate, speaker_encoder)

        samples.append(
            {
                "token_ids": token_ids,
                "durations": durations,
                "pitch": interpolate_1d(pitch, target_length),
                "energy": interpolate_1d(energy, target_length),
                "target_mel": target_mel,
                "speaker_embedding": speaker_embedding,
            }
        )
        total_frames += target_length
        total_tokens += int(token_ids.numel())

    if not samples:
        raise ValueError("None of the TTS examples produced usable text/audio pairs.")

    frames_per_token = max(1, int(round(total_frames / max(1, total_tokens))))
    return samples, symbol_table, frames_per_token


def evaluate_lid(model: MultiHeadLIDModel, loader: DataLoader, device: torch.device) -> dict[str, float]:
    model.eval()
    all_targets = []
    all_predictions = []

    with torch.no_grad():
        for batch in loader:
            features = batch["features"].to(device)
            outputs = model(features)
            predictions = predict_frame_labels(outputs).cpu().reshape(-1)
            targets = batch["frame_labels"].reshape(-1)
            all_predictions.append(predictions)
            all_targets.append(targets)

    targets = torch.cat(all_targets, dim=0)
    predictions = torch.cat(all_predictions, dim=0)
    return frame_f1_score(targets, predictions, num_classes=2)


def evaluate_antispoof(model: AntiSpoofCM, loader: DataLoader, device: torch.device) -> dict[str, float]:
    model.eval()
    scores = []
    labels = []
    correct = 0
    total = 0

    with torch.no_grad():
        for batch in loader:
            logits = model(batch["features"].to(device))
            probabilities = torch.softmax(logits, dim=-1)[:, 1].cpu()
            predictions = logits.argmax(dim=-1).cpu()
            labels.append(batch["labels"])
            scores.append(probabilities)
            correct += (predictions == batch["labels"]).sum().item()
            total += batch["labels"].numel()

    label_tensor = torch.cat(labels)
    score_tensor = torch.cat(scores)
    return {"accuracy": correct / max(1, total), "eer": compute_eer(label_tensor, score_tensor)}


def train_lid(args):
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    train_loader = DataLoader(LIDDataset(args.train_manifest), batch_size=args.batch_size, shuffle=True, collate_fn=collate_lid)
    val_loader = DataLoader(LIDDataset(args.val_manifest), batch_size=args.batch_size, shuffle=False, collate_fn=collate_lid) if args.val_manifest else None

    model = MultiHeadLIDModel().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    weight_info = _compute_lid_training_weights(args.train_manifest, device)
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    best_metric = float("-inf")
    best_epoch = 0
    best_metrics: dict[str, float] | None = None

    print(
        "frame_counts="
        f"{weight_info['frame_counts'].tolist()} "
        f"frame_weights={[round(float(x), 4) for x in weight_info['frame'].tolist()]}"
    )
    print(
        "utterance_counts="
        f"{weight_info['utterance_counts'].tolist()} "
        f"utterance_weights={[round(float(x), 4) for x in weight_info['utterance'].tolist()]}"
    )
    print(
        "switch_counts="
        f"{weight_info['switch_counts'].tolist()} "
        f"switch_weights={[round(float(x), 4) for x in weight_info['switch'].tolist()]}"
    )

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0

        for batch in train_loader:
            optimizer.zero_grad()
            outputs = model(batch["features"].to(device))
            losses = compute_lid_loss(
                outputs=outputs,
                frame_labels=batch["frame_labels"].to(device),
                utterance_labels=batch["utterance_labels"].to(device) if weight_info["use_utterance"] else None,
                switch_labels=batch["switch_labels"].to(device) if weight_info["use_switch"] else None,
                frame_mask=batch["frame_mask"].to(device),
                frame_class_weights=weight_info["frame"],
                utterance_class_weights=weight_info["utterance"] if weight_info["use_utterance"] else None,
                switch_class_weights=weight_info["switch"] if weight_info["use_switch"] else None,
            )
            losses["loss"].backward()
            optimizer.step()
            running_loss += losses["loss"].item()

        message = f"epoch={epoch} train_loss={running_loss / max(1, len(train_loader)):.4f}"
        if val_loader is not None:
            metrics = evaluate_lid(model, val_loader, device)
            message += (
                f" macro_f1={metrics['macro_f1']:.4f}"
                f" english_f1={metrics['class_0_f1']:.4f}"
                f" hindi_f1={metrics['class_1_f1']:.4f}"
            )
            if metrics["macro_f1"] > best_metric:
                best_metric = metrics["macro_f1"]
                best_epoch = epoch
                best_metrics = metrics
                torch.save(model.state_dict(), args.output)
                message += " best=updated"
        print(message)

    if val_loader is None:
        torch.save(model.state_dict(), args.output)
        print(f"saved={args.output}")
    else:
        print(
            f"saved_best={args.output} best_epoch={best_epoch} "
            f"best_macro_f1={best_metric:.4f}"
        )
        if best_metrics is not None:
            print(
                "best_metrics="
                f"english_f1={best_metrics['class_0_f1']:.4f} "
                f"hindi_f1={best_metrics['class_1_f1']:.4f}"
            )


def train_antispoof(args):
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    train_loader = DataLoader(AntiSpoofDataset(args.train_manifest), batch_size=args.batch_size, shuffle=True, collate_fn=collate_antispoof)
    val_loader = DataLoader(AntiSpoofDataset(args.val_manifest), batch_size=args.batch_size, shuffle=False, collate_fn=collate_antispoof) if args.val_manifest else None

    model = AntiSpoofCM().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    criterion = torch.nn.CrossEntropyLoss()
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            logits = model(batch["features"].to(device))
            loss = criterion(logits, batch["labels"].to(device))
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        message = f"epoch={epoch} train_loss={running_loss / max(1, len(train_loader)):.4f}"
        if val_loader is not None:
            metrics = evaluate_antispoof(model, val_loader, device)
            message += f" accuracy={metrics['accuracy']:.4f} eer={metrics['eer']:.4f}"
        print(message)

    torch.save(model.state_dict(), args.output)
    print(f"saved={args.output}")


def train_tts(args):
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    examples = _resolve_tts_examples(args)
    speaker_encoder = _load_speaker_encoder(args.speaker_checkpoint)
    samples, symbol_table, frames_per_token = _prepare_tts_samples(
        examples=examples,
        sample_rate=args.sample_rate,
        speaker_encoder=speaker_encoder,
    )

    speaker_dim = int(samples[0]["speaker_embedding"].numel())
    model = SimpleConditionedTTS(
        vocab_size=max(symbol_table.values()) + 1,
        speaker_dim=speaker_dim,
        hidden_dim=args.hidden_dim,
        mel_dim=80,
        dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)

    print(
        f"tts_examples={len(samples)} symbols={len(symbol_table)} "
        f"frames_per_token={frames_per_token} sample_rate={args.sample_rate}"
    )

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0

        for sample in samples:
            optimizer.zero_grad()
            predicted_mel = model(
                sample["token_ids"].unsqueeze(0).to(device),
                sample["durations"].unsqueeze(0).to(device),
                sample["speaker_embedding"].unsqueeze(0).to(device),
                sample["pitch"].unsqueeze(0).to(device),
                sample["energy"].unsqueeze(0).to(device),
            )
            target_mel = sample["target_mel"].unsqueeze(0).to(device)
            l1 = F.l1_loss(predicted_mel, target_mel)
            mse = F.mse_loss(predicted_mel, target_mel)
            loss = l1 + (0.5 * mse)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        print(f"epoch={epoch} train_loss={running_loss / max(1, len(samples)):.4f}")

    payload = {
        "model_state_dict": model.state_dict(),
        "symbol_table": symbol_table,
        "frames_per_token": frames_per_token,
        "sample_rate": args.sample_rate,
        "speaker_dim": speaker_dim,
        "hidden_dim": args.hidden_dim,
        "train_examples": len(samples),
    }
    torch.save(payload, args.output)
    print(f"saved={args.output}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Training CLI for the assignment models")
    subparsers = parser.add_subparsers(dest="task", required=True)

    lid_parser = subparsers.add_parser("lid")
    lid_parser.add_argument("--train-manifest", required=True)
    lid_parser.add_argument("--val-manifest", default=None)
    lid_parser.add_argument("--output", default="checkpoints/lid_model.pt")
    lid_parser.add_argument("--epochs", type=int, default=15)
    lid_parser.add_argument("--batch-size", type=int, default=4)
    lid_parser.add_argument("--lr", type=float, default=1e-3)
    lid_parser.add_argument("--cpu", action="store_true")

    spoof_parser = subparsers.add_parser("antispoof")
    spoof_parser.add_argument("--train-manifest", required=True)
    spoof_parser.add_argument("--val-manifest", default=None)
    spoof_parser.add_argument("--output", default="checkpoints/antispoof_model.pt")
    spoof_parser.add_argument("--epochs", type=int, default=15)
    spoof_parser.add_argument("--batch-size", type=int, default=8)
    spoof_parser.add_argument("--lr", type=float, default=1e-3)
    spoof_parser.add_argument("--cpu", action="store_true")

    tts_parser = subparsers.add_parser("tts")
    tts_parser.add_argument("--manifest", default=None)
    tts_parser.add_argument("--audio-path", default=None)
    tts_parser.add_argument("--text", default=None)
    tts_parser.add_argument("--text-path", default=None)
    tts_parser.add_argument("--text-json", default=None)
    tts_parser.add_argument("--output", default="checkpoints/tts_model.pt")
    tts_parser.add_argument("--speaker-checkpoint", default=None)
    tts_parser.add_argument("--epochs", type=int, default=20)
    tts_parser.add_argument("--lr", type=float, default=1e-3)
    tts_parser.add_argument("--max-segments", type=int, default=None)
    tts_parser.add_argument("--sample-rate", type=int, default=22050)
    tts_parser.add_argument("--hidden-dim", type=int, default=256)
    tts_parser.add_argument("--dropout", type=float, default=0.1)
    tts_parser.add_argument("--cpu", action="store_true")
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    if args.task == "lid":
        train_lid(args)
    elif args.task == "antispoof":
        train_antispoof(args)
    elif args.task == "tts":
        train_tts(args)


if __name__ == "__main__":
    main()

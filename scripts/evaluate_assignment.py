import argparse
import json
import os
import re
import sys

import torch
from torch.utils.data import DataLoader


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from models.anti_spoof import AntiSpoofCM
from models.lid_model import MultiHeadLIDModel
from train import (
    AntiSpoofDataset,
    LIDDataset,
    _read_jsonl,
    collate_antispoof,
    collate_lid,
    evaluate_antispoof,
    evaluate_lid,
)
from utils.adversarial import WaveformLIDWrapper, find_minimum_epsilon
from utils.audio_utils import compute_log_mel, load_audio
from utils.metrics import compute_mcd, compute_wer, switch_boundary_precision
from scripts.generate_lid_manifests import HINDI_LABEL, weighted_word_spans


TOKEN_PATTERN = re.compile(r"[\u0900-\u097F]+|[A-Za-z0-9']+", re.UNICODE)
DEVANAGARI_PATTERN = re.compile(r"[\u0900-\u097F]")
ROMANIZED_HINDI_WORDS = {
    "aap",
    "aur",
    "bahut",
    "desh",
    "ek",
    "haan",
    "hai",
    "hain",
    "hum",
    "ka",
    "kar",
    "karna",
    "ki",
    "kya",
    "mera",
    "meri",
    "mujhe",
    "nahi",
    "par",
    "tha",
    "thi",
    "ye",
    "yeh",
}
AMBIGUOUS_ROMAN_WORDS = {"to", "the", "india", "log"}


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


def _load_boundaries(path: str) -> list[float]:
    with open(path, "r", encoding="utf-8") as handle:
        if path.endswith(".json"):
            payload = json.load(handle)
            if isinstance(payload, dict):
                payload = payload.get("boundaries", [])
            return [float(item) for item in payload]
        content = handle.read().strip()
    if not content:
        return []
    return [float(part.strip()) for part in content.replace("\n", ",").split(",") if part.strip()]


def _classify_token_language(token: str) -> int | None:
    if DEVANAGARI_PATTERN.search(token):
        return HINDI_LABEL
    lower = token.lower()
    if lower in AMBIGUOUS_ROMAN_WORDS:
        return 0
    if lower in ROMANIZED_HINDI_WORDS:
        return HINDI_LABEL
    if re.fullmatch(r"[A-Za-z0-9']+", token):
        return 0
    return None


def _filter_text_by_language(text: str, language_label: int) -> str:
    filtered = [
        token
        for token in TOKEN_PATTERN.findall(text)
        if _classify_token_language(token) == language_label
    ]
    return " ".join(filtered)


def _boundaries_from_transcript(transcript_json_path: str) -> list[float]:
    with open(transcript_json_path, "r", encoding="utf-8") as handle:
        transcript = json.load(handle)

    boundaries: list[float] = []
    for segment in transcript.get("segments", []):
        spans = weighted_word_spans(
            text=str(segment.get("text", "")),
            start_sec=float(segment.get("start_sec", 0.0)),
            end_sec=float(segment.get("end_sec", 0.0)),
        )
        for index in range(1, len(spans)):
            if int(spans[index]["language"]) != int(spans[index - 1]["language"]):
                boundaries.append(round(float(spans[index]["start_sec"]), 3))
    return boundaries


def _load_predicted_boundaries(summary_path: str) -> list[float]:
    with open(summary_path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    return [float(item) for item in payload.get("lid", {}).get("switch_boundaries_sec", [])]


def _select_adversarial_example(manifest_path: str) -> tuple[str, torch.Tensor]:
    examples = _read_jsonl(manifest_path)
    best_example = max(
        examples,
        key=lambda example: sum(1 for label in example.get("frame_labels", []) if int(label) == HINDI_LABEL),
    )
    frame_labels = torch.tensor(best_example["frame_labels"], dtype=torch.long)
    return str(best_example["audio_path"]), frame_labels


def main():
    parser = argparse.ArgumentParser(description="Evaluate the assignment metrics that can be computed locally.")
    parser.add_argument("--reference-text", default=None)
    parser.add_argument("--hypothesis-text", default=None)
    parser.add_argument("--reference-transcript-json", default=None)
    parser.add_argument("--predicted-summary", default=None)
    parser.add_argument("--reference-boundaries", default=None)
    parser.add_argument("--reference-audio", default="data/student_voice_ref.wav")
    parser.add_argument("--synth-audio", default="data/output_LRL_cloned.wav")
    parser.add_argument("--lid-checkpoint", default="checkpoints/lid_model.pt")
    parser.add_argument("--lid-val-manifest", default="manifests/lid_val.jsonl")
    parser.add_argument("--antispoof-checkpoint", default="checkpoints/antispoof_model.pt")
    parser.add_argument("--spoof-val-manifest", default="manifests/spoof_val.jsonl")
    parser.add_argument("--adversarial-manifest", default="manifests/lid_val.jsonl")
    parser.add_argument("--epsilon-values", nargs="*", type=float, default=[0.0005, 0.001, 0.002, 0.003, 0.005, 0.008, 0.01])
    parser.add_argument("--output", default="outputs/evaluation_metrics.json")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    results: dict[str, object] = {}
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")

    reference_text = None
    hypothesis_text = None
    if args.reference_text and os.path.exists(args.reference_text):
        reference_text = _read_text_reference(args.reference_text)
    elif args.reference_transcript_json and os.path.exists(args.reference_transcript_json):
        reference_text = _read_text_reference(args.reference_transcript_json)

    if args.hypothesis_text and os.path.exists(args.hypothesis_text):
        hypothesis_text = _read_text_reference(args.hypothesis_text)
    elif args.predicted_summary and os.path.exists(args.predicted_summary):
        with open(args.predicted_summary, "r", encoding="utf-8") as handle:
            hypothesis_text = str(json.load(handle).get("transcript_text", "")).strip()

    if reference_text and hypothesis_text:
        english_reference = _filter_text_by_language(reference_text, 0)
        english_hypothesis = _filter_text_by_language(hypothesis_text, 0)
        hindi_reference = _filter_text_by_language(reference_text, HINDI_LABEL)
        hindi_hypothesis = _filter_text_by_language(hypothesis_text, HINDI_LABEL)
        results["english_wer"] = compute_wer(english_reference, english_hypothesis)
        results["hindi_wer"] = compute_wer(hindi_reference, hindi_hypothesis)
        results["reference_token_counts"] = {
            "english": len(TOKEN_PATTERN.findall(english_reference)),
            "hindi": len(TOKEN_PATTERN.findall(hindi_reference)),
        }

    if os.path.exists(args.reference_audio) and os.path.exists(args.synth_audio):
        reference_waveform, reference_sample_rate = load_audio(args.reference_audio, target_sample_rate=22050, mono=True)
        synth_waveform, synth_sample_rate = load_audio(args.synth_audio, target_sample_rate=22050, mono=True)
        reference_mel = compute_log_mel(reference_waveform, reference_sample_rate, n_fft=1024, hop_length=256)
        synth_mel = compute_log_mel(synth_waveform, synth_sample_rate, n_fft=1024, hop_length=256)
        results["mcd"] = compute_mcd(reference_mel, synth_mel)

    if os.path.exists(args.lid_checkpoint) and os.path.exists(args.lid_val_manifest):
        lid_model = MultiHeadLIDModel().to(device)
        lid_model.load_state_dict(torch.load(args.lid_checkpoint, map_location=device))
        lid_loader = DataLoader(LIDDataset(args.lid_val_manifest), batch_size=4, shuffle=False, collate_fn=collate_lid)
        results["lid_validation"] = evaluate_lid(lid_model, lid_loader, device)

    reference_boundaries = None
    if args.reference_boundaries and os.path.exists(args.reference_boundaries):
        reference_boundaries = _load_boundaries(args.reference_boundaries)
    elif args.reference_transcript_json and os.path.exists(args.reference_transcript_json):
        reference_boundaries = _boundaries_from_transcript(args.reference_transcript_json)

    if reference_boundaries is not None and args.predicted_summary and os.path.exists(args.predicted_summary):
        predicted_boundaries = _load_predicted_boundaries(args.predicted_summary)
        results["switch_precision_200ms"] = switch_boundary_precision(reference_boundaries, predicted_boundaries)
        results["switch_boundary_counts"] = {
            "reference": len(reference_boundaries),
            "predicted": len(predicted_boundaries),
        }

    if os.path.exists(args.antispoof_checkpoint) and os.path.exists(args.spoof_val_manifest):
        antispoof_model = AntiSpoofCM().to(device)
        antispoof_model.load_state_dict(torch.load(args.antispoof_checkpoint, map_location=device))
        spoof_loader = DataLoader(
            AntiSpoofDataset(args.spoof_val_manifest),
            batch_size=8,
            shuffle=False,
            collate_fn=collate_antispoof,
        )
        results["antispoof_validation"] = evaluate_antispoof(antispoof_model, spoof_loader, device)

    if os.path.exists(args.lid_checkpoint) and os.path.exists(args.adversarial_manifest):
        lid_model = MultiHeadLIDModel().to(device)
        lid_model.load_state_dict(torch.load(args.lid_checkpoint, map_location=device))
        lid_model.eval()
        adversarial_audio_path, frame_labels = _select_adversarial_example(args.adversarial_manifest)
        waveform, sample_rate = load_audio(adversarial_audio_path, target_sample_rate=16000, mono=True)
        wrapped_model = WaveformLIDWrapper(lid_model, sample_rate=sample_rate).to(device)
        epsilon_result = find_minimum_epsilon(
            model=wrapped_model,
            waveform=waveform.squeeze(0).to(device),
            frame_labels=frame_labels.to(device),
            epsilon_values=args.epsilon_values,
        )
        results["adversarial"] = {
            "audio_path": adversarial_audio_path,
            "epsilon": epsilon_result["epsilon"],
            "snr_db": epsilon_result["snr_db"],
            "flip_rate": epsilon_result["flip_rate"],
            "source_frame_count": epsilon_result.get("source_frame_count", 0),
            "attack": "targeted_hindi_to_english",
        }

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(results, handle, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

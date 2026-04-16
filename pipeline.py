import argparse
import json
import os
import urllib.error

import torch

from models.lid_model import MultiHeadLIDModel
from models.speaker_encoder import SpeakerEncoder
from models.tts_model import (
    SimpleConditionedTTS,
    build_symbol_table,
    fit_token_durations,
    mel_to_waveform,
    text_to_tensor,
)
from utils.audio_utils import (
    compute_log_mel,
    interpolate_1d,
    load_audio,
    match_waveform_duration,
    save_audio,
    spectral_subtraction,
    waveform_duration_seconds,
)
from utils.constrained_decode import ConstrainedWhisperTranscriber, save_transcription
from utils.ipa import to_ipa
from utils.prosody import extract_pitch_and_energy, warp_prosody
from utils.translate import translate


LANGUAGE_MAP = {0: "english", 1: "hindi"}


def _load_transcription(path: str) -> dict[str, object]:
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict) or "text" not in payload:
        raise ValueError(f"{path} must be a transcript JSON object with a top-level 'text' field.")
    payload.setdefault("segments", [])
    return payload


def _frame_runs(labels: list[int]) -> list[tuple[int, int, int]]:
    if not labels:
        return []

    runs: list[tuple[int, int, int]] = []
    start = 0
    current = labels[0]
    for index, label in enumerate(labels[1:], start=1):
        if label == current:
            continue
        runs.append((start, index, current))
        start = index
        current = label
    runs.append((start, len(labels), current))
    return runs


def _smooth_short_language_runs(labels: list[int], min_run_frames: int) -> list[int]:
    if min_run_frames <= 1 or not labels:
        return labels

    smoothed = labels[:]
    changed = True
    while changed:
        changed = False
        runs = _frame_runs(smoothed)
        for run_index, (start, end, label) in enumerate(runs):
            if end - start >= min_run_frames:
                continue

            previous_label = runs[run_index - 1][2] if run_index > 0 else None
            next_label = runs[run_index + 1][2] if run_index + 1 < len(runs) else None
            replacement = previous_label if previous_label is not None else next_label
            if previous_label is not None and previous_label == next_label:
                replacement = previous_label
            if replacement is None or replacement == label:
                continue

            for frame_index in range(start, end):
                smoothed[frame_index] = replacement
            changed = True
            break
    return smoothed


def _boundaries_from_frame_labels(
    frame_labels: torch.Tensor,
    frame_hop_seconds: float,
    min_run_seconds: float = 0.20,
    min_gap_seconds: float = 0.20,
) -> list[float]:
    min_run_frames = max(1, int(round(min_run_seconds / frame_hop_seconds)))
    min_gap_frames = max(1, int(round(min_gap_seconds / frame_hop_seconds)))
    labels = _smooth_short_language_runs(frame_labels.tolist(), min_run_frames=min_run_frames)

    boundaries = []
    last_boundary_frame = -min_gap_frames
    for frame_index in range(1, len(labels)):
        if labels[frame_index] == labels[frame_index - 1]:
            continue
        if frame_index - last_boundary_frame < min_gap_frames:
            continue
        boundaries.append(round(frame_index * frame_hop_seconds, 3))
        last_boundary_frame = frame_index
    return boundaries


def extract_reference_embedding(reference_audio_path: str, speaker_checkpoint: str | None = None) -> torch.Tensor:
    waveform, sample_rate = load_audio(reference_audio_path, target_sample_rate=16000, mono=True)
    mel = compute_log_mel(waveform, sample_rate).unsqueeze(0)
    encoder = SpeakerEncoder()
    if speaker_checkpoint and os.path.exists(speaker_checkpoint):
        encoder.load_state_dict(torch.load(speaker_checkpoint, map_location="cpu"))
    encoder.eval()
    with torch.no_grad():
        embedding = encoder(mel)
    return embedding.squeeze(0)


def run_lid(
    waveform: torch.Tensor,
    sample_rate: int,
    lid_checkpoint: str | None = None,
) -> dict[str, object]:
    features = compute_log_mel(waveform, sample_rate).unsqueeze(0)
    model = MultiHeadLIDModel()
    if lid_checkpoint and os.path.exists(lid_checkpoint):
        model.load_state_dict(torch.load(lid_checkpoint, map_location="cpu"))
    else:
        return {"status": "skipped", "reason": "No trained LID checkpoint was provided."}

    model.eval()
    with torch.no_grad():
        outputs = model(features)

    frame_predictions = outputs.frame_logits.argmax(dim=-1).squeeze(0)
    frame_hop_seconds = 160 / sample_rate
    boundaries = _boundaries_from_frame_labels(frame_predictions, frame_hop_seconds=frame_hop_seconds)

    counts = torch.bincount(frame_predictions, minlength=2).tolist()
    return {
        "status": "ok",
        "frame_count": int(frame_predictions.numel()),
        "language_histogram": {LANGUAGE_MAP[index]: int(count) for index, count in enumerate(counts)},
        "switch_boundaries_sec": boundaries,
    }


def synthesize_with_prosody(
    translated_text: str,
    ipa_text: str,
    speaker_embedding: torch.Tensor,
    reference_pitch: torch.Tensor,
    reference_energy: torch.Tensor,
    tts_checkpoint: str,
    output_audio_path: str,
    target_duration_seconds: float | None = None,
) -> dict[str, object]:
    checkpoint = torch.load(tts_checkpoint, map_location="cpu")
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        symbol_table = checkpoint.get("symbol_table", {})
        frames_per_token = int(checkpoint.get("frames_per_token", 6))
        sample_rate = int(checkpoint.get("sample_rate", 22050))
        speaker_dim = int(checkpoint.get("speaker_dim", 256))
        hidden_dim = int(checkpoint.get("hidden_dim", 0))
        state_dict = checkpoint["model_state_dict"]
    else:
        symbol_table = build_symbol_table(ipa_text or translated_text)
        frames_per_token = 6
        sample_rate = 22050
        speaker_dim = 256
        hidden_dim = 0
        state_dict = checkpoint

    if not hidden_dim and isinstance(state_dict, dict) and "token_embedding.weight" in state_dict:
        hidden_dim = int(state_dict["token_embedding.weight"].shape[1])
    hidden_dim = hidden_dim or 256

    if not symbol_table:
        symbol_table = build_symbol_table(ipa_text or translated_text)
    if not symbol_table:
        return {"status": "skipped", "reason": "Empty transcript after ASR prevented TTS tokenization."}

    candidate_texts = [ipa_text, translated_text]
    scored_candidates = [
        (text_to_tensor(text, symbol_table).numel(), text)
        for text in candidate_texts
        if text
    ]
    if not scored_candidates:
        return {"status": "skipped", "reason": "No text was available for TTS tokenization."}
    _, tts_text = max(scored_candidates, key=lambda item: item[0])
    token_ids = text_to_tensor(tts_text, symbol_table)
    if token_ids.numel() == 0:
        return {"status": "skipped", "reason": "The TTS symbol table did not cover any characters in the translated text."}

    total_frames = max(1, int(token_ids.numel())) * frames_per_token
    durations = fit_token_durations(token_ids, total_frames).unsqueeze(0)

    model = SimpleConditionedTTS(
        vocab_size=max(symbol_table.values()) + 1,
        speaker_dim=speaker_dim,
        hidden_dim=hidden_dim,
    )
    model.load_state_dict(state_dict)
    model.eval()

    base_pitch = interpolate_1d(reference_pitch, total_frames).unsqueeze(0)
    base_energy = interpolate_1d(reference_energy, total_frames).unsqueeze(0)

    with torch.no_grad():
        mel = model(
            token_ids.unsqueeze(0),
            durations,
            speaker_embedding.unsqueeze(0),
            base_pitch,
            base_energy,
        )
        base_waveform = mel_to_waveform(mel, sample_rate=sample_rate)
        synth_pitch, synth_energy = extract_pitch_and_energy(base_waveform, sample_rate)
        warped_pitch, warped_energy = warp_prosody(reference_pitch, reference_energy, synth_pitch, synth_energy)
        mel = model(
            token_ids.unsqueeze(0),
            durations,
            speaker_embedding.unsqueeze(0),
            warped_pitch.unsqueeze(0),
            warped_energy.unsqueeze(0),
        )
        waveform = mel_to_waveform(mel, sample_rate=sample_rate)

    waveform = match_waveform_duration(waveform, sample_rate, target_duration_seconds)
    save_audio(output_audio_path, waveform, sample_rate)
    return {
        "status": "ok",
        "output_audio": output_audio_path,
        "sample_rate": sample_rate,
        "token_count": int(token_ids.numel()),
        "duration_seconds": round(waveform_duration_seconds(waveform, sample_rate), 3),
        "target_duration_seconds": None if target_duration_seconds is None else round(target_duration_seconds, 3),
    }


def main():
    parser = argparse.ArgumentParser(description="Speech Understanding assignment pipeline")
    parser.add_argument("--input-audio", default="data/original_segment.wav")
    parser.add_argument("--voice-ref", default="data/student_voice_ref.wav")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--model-name", default="base")
    parser.add_argument("--transcript-json", default=None, help="Use an existing transcript JSON and skip Whisper ASR.")
    parser.add_argument("--language", default=None)
    parser.add_argument("--target-language", default="maithili")
    parser.add_argument("--syllabus-corpus", default="resources/syllabus_seed_corpus.txt")
    parser.add_argument("--technical-terms", default="resources/technical_terms.txt")
    parser.add_argument("--lexicon", default="resources/maithili_technical_lexicon.tsv")
    parser.add_argument("--lid-checkpoint", default="checkpoints/lid_model.pt")
    parser.add_argument("--speaker-checkpoint", default=None)
    parser.add_argument("--tts-checkpoint", default="checkpoints/tts_model.pt")
    parser.add_argument("--window-seconds", type=float, default=30.0)
    parser.add_argument("--hop-seconds", type=float, default=30.0)
    parser.add_argument("--max-segments", type=int, default=None)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    cleaned_audio_path = os.path.join(args.output_dir, "cleaned_original.wav")
    transcript_json_path = os.path.join(args.output_dir, "transcript.json")
    ipa_path = os.path.join(args.output_dir, "transcript_ipa.txt")
    translated_path = os.path.join(args.output_dir, f"transcript_{args.target_language}.txt")
    summary_path = os.path.join(args.output_dir, "pipeline_summary.json")
    tts_output_path = os.path.join(args.output_dir, "output_LRL_cloned.wav")

    waveform, sample_rate = load_audio(args.input_audio, target_sample_rate=16000, mono=True)
    cleaned = spectral_subtraction(waveform, sample_rate)
    save_audio(cleaned_audio_path, cleaned, sample_rate)

    if args.transcript_json:
        transcription = _load_transcription(args.transcript_json)
    else:
        try:
            transcriber = ConstrainedWhisperTranscriber(
                model_name=args.model_name,
                syllabus_corpus_path=args.syllabus_corpus,
                technical_terms_path=args.technical_terms,
                language=args.language,
            )
        except urllib.error.URLError as error:
            raise RuntimeError(
                f"Whisper model '{args.model_name}' is not cached locally and could not be downloaded. "
                "Use --model-name for a cached model or pass --transcript-json to reuse an existing transcript."
            ) from error
        transcription = transcriber.transcribe_waveform(
            cleaned.squeeze(0),
            sample_rate,
            window_seconds=args.window_seconds,
            hop_seconds=args.hop_seconds,
            max_segments=args.max_segments,
        )
    save_transcription(transcript_json_path, transcription)

    transcript_text = str(transcription["text"])
    ipa_text = to_ipa(transcript_text)
    translated_text = translate(transcript_text, lexicon_path=args.lexicon)

    with open(ipa_path, "w", encoding="utf-8") as handle:
        handle.write(ipa_text + "\n")
    with open(translated_path, "w", encoding="utf-8") as handle:
        handle.write(translated_text + "\n")

    lid_summary = run_lid(cleaned, sample_rate, lid_checkpoint=args.lid_checkpoint)

    prosody_pitch, prosody_energy = extract_pitch_and_energy(cleaned, sample_rate)
    if transcription.get("segments"):
        target_duration_seconds = max(float(segment.get("end_sec", 0.0)) for segment in transcription["segments"])
    else:
        target_duration_seconds = waveform_duration_seconds(cleaned, sample_rate)
    tts_summary: dict[str, object] = {
        "status": "skipped",
        "reason": "Provide both a valid PCM speaker reference WAV and a trained TTS checkpoint to run synthesis.",
    }

    if args.tts_checkpoint and os.path.exists(args.tts_checkpoint):
        try:
            speaker_embedding = extract_reference_embedding(args.voice_ref, speaker_checkpoint=args.speaker_checkpoint)
            tts_summary = synthesize_with_prosody(
                translated_text=translated_text,
                ipa_text=ipa_text,
                speaker_embedding=speaker_embedding,
                reference_pitch=prosody_pitch,
                reference_energy=prosody_energy,
                tts_checkpoint=args.tts_checkpoint,
                output_audio_path=tts_output_path,
                target_duration_seconds=target_duration_seconds,
            )
        except RuntimeError as error:
            tts_summary = {"status": "skipped", "reason": str(error)}

    summary = {
        "input_audio": args.input_audio,
        "cleaned_audio": cleaned_audio_path,
        "transcript_text": transcript_text,
        "ipa_text_path": ipa_path,
        "translated_text_path": translated_path,
        "lid": lid_summary,
        "tts": tts_summary,
        "target_language": args.target_language,
    }

    with open(summary_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

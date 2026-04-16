import argparse
import os
import re
import sys
import unicodedata

import numpy as np
import torch
import torchaudio
from scipy.io import wavfile
from transformers import AutoTokenizer, VitsModel


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from utils.audio_utils import match_waveform_duration, normalize_waveform


SENTENCE_PATTERN = re.compile(r"[^।.!?\n]+[।.!?]?", re.UNICODE)
DEVANAGARI_OR_SPACE_PATTERN = re.compile(r"[^\u0900-\u097F\s।,.!?-]+", re.UNICODE)


def _read_text(path: str) -> str:
    with open(path, "r", encoding="utf-8") as handle:
        return " ".join(handle.read().split())


def _sanitize_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = DEVANAGARI_OR_SPACE_PATTERN.sub(" ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _chunk_text(text: str, max_chars: int) -> list[str]:
    text = _sanitize_text(text)
    chunks: list[str] = []
    current = ""
    for sentence in SENTENCE_PATTERN.findall(text):
        sentence = sentence.strip()
        if not sentence:
            continue
        if len(current) + len(sentence) + 1 <= max_chars:
            current = f"{current} {sentence}".strip()
            continue
        if current:
            chunks.append(current)
        if len(sentence) <= max_chars:
            current = sentence
        else:
            for start in range(0, len(sentence), max_chars):
                chunks.append(sentence[start : start + max_chars])
            current = ""
    if current:
        chunks.append(current)
    return chunks


def _synthesize_chunks(
    text_chunks: list[str],
    model_name: str,
    device: torch.device,
    noise_scale: float,
    noise_scale_duration: float,
) -> tuple[torch.Tensor, int]:
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = VitsModel.from_pretrained(model_name).to(device)
    model.eval()

    waveforms = []
    silence = torch.zeros(1, int(0.18 * model.config.sampling_rate), dtype=torch.float32)
    with torch.no_grad():
        for index, chunk in enumerate(text_chunks):
            inputs = tokenizer(chunk, return_tensors="pt").to(device)
            if inputs["input_ids"].numel() <= 1:
                continue
            try:
                output = model(
                    **inputs,
                    noise_scale=noise_scale,
                    noise_scale_duration=noise_scale_duration,
                ).waveform
            except RuntimeError as error:
                if len(chunk) <= 20:
                    print(f"Skipping chunk {index} after VITS failure: {error}", file=sys.stderr)
                    continue
                midpoint = len(chunk) // 2
                subchunks = [chunk[:midpoint].strip(), chunk[midpoint:].strip()]
                for subchunk in subchunks:
                    if not subchunk:
                        continue
                    sub_inputs = tokenizer(subchunk, return_tensors="pt").to(device)
                    if sub_inputs["input_ids"].numel() <= 1:
                        continue
                    sub_output = model(
                        **sub_inputs,
                        noise_scale=noise_scale,
                        noise_scale_duration=noise_scale_duration,
                    ).waveform
                    sub_waveform = sub_output.detach().cpu()
                    if sub_waveform.ndim == 1:
                        sub_waveform = sub_waveform.unsqueeze(0)
                    waveforms.extend([sub_waveform, silence])
                continue
            waveform = output.detach().cpu()
            if waveform.ndim == 1:
                waveform = waveform.unsqueeze(0)
            waveforms.extend([waveform, silence])

    if not waveforms:
        raise ValueError("No synthesizable text chunks were produced.")
    return normalize_waveform(torch.cat(waveforms, dim=-1)), int(model.config.sampling_rate)


def main():
    parser = argparse.ArgumentParser(description="Synthesize Maithili text using Meta MMS-TTS.")
    parser.add_argument("--text-file", default="outputs/final_fixed_from_cache/transcript_maithili.txt")
    parser.add_argument("--output", default="data/output_LRL_cloned.wav")
    parser.add_argument("--model-name", default="facebook/mms-tts-mai")
    parser.add_argument("--max-chars", type=int, default=180)
    parser.add_argument("--target-duration", type=float, default=600.0)
    parser.add_argument("--sample-rate", type=int, default=22050)
    parser.add_argument("--noise-scale", type=float, default=0.667)
    parser.add_argument("--noise-scale-duration", type=float, default=0.8)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    text = _read_text(args.text_file)
    chunks = _chunk_text(text, max_chars=args.max_chars)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    waveform, source_sample_rate = _synthesize_chunks(
        text_chunks=chunks,
        model_name=args.model_name,
        device=device,
        noise_scale=args.noise_scale,
        noise_scale_duration=args.noise_scale_duration,
    )
    if source_sample_rate != args.sample_rate:
        waveform = torchaudio.functional.resample(waveform, source_sample_rate, args.sample_rate)
    waveform = match_waveform_duration(waveform, args.sample_rate, args.target_duration)

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    audio = waveform.squeeze(0).clamp(-1.0, 1.0).numpy()
    wavfile.write(args.output, args.sample_rate, (audio * np.iinfo(np.int16).max).astype(np.int16))
    print(
        {
            "output": args.output,
            "model_name": args.model_name,
            "chunks": len(chunks),
            "sample_rate": args.sample_rate,
            "duration_seconds": round(waveform.size(-1) / float(args.sample_rate), 3),
        }
    )


if __name__ == "__main__":
    main()

import contextlib
import math
import os
import wave

import torch
import torch.nn.functional as F
import torchaudio


def _decode_pcm_bytes(raw_bytes: bytes, sample_width: int) -> torch.Tensor:
    writable_bytes = bytearray(raw_bytes)
    if sample_width == 1:
        samples = torch.frombuffer(writable_bytes, dtype=torch.uint8).to(torch.float32)
        return (samples - 128.0) / 128.0
    if sample_width == 2:
        samples = torch.frombuffer(writable_bytes, dtype=torch.int16).to(torch.float32)
        return samples / 32768.0
    if sample_width == 3:
        byte_view = torch.frombuffer(writable_bytes, dtype=torch.uint8).view(-1, 3).to(torch.int32)
        samples = byte_view[:, 0] | (byte_view[:, 1] << 8) | (byte_view[:, 2] << 16)
        sign_mask = 1 << 23
        samples = (samples ^ sign_mask) - sign_mask
        return samples.to(torch.float32) / float(sign_mask)
    if sample_width == 4:
        samples = torch.frombuffer(writable_bytes, dtype=torch.int32).to(torch.float32)
        return samples / float(1 << 31)
    raise ValueError(f"Unsupported PCM sample width: {sample_width} bytes")


def normalize_waveform(waveform: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    peak = waveform.abs().amax().clamp_min(eps)
    return waveform / peak


def load_audio(path: str, target_sample_rate: int = 16000, mono: bool = True) -> tuple[torch.Tensor, int]:
    try:
        with contextlib.closing(wave.open(path, "rb")) as wav_file:
            channels = wav_file.getnchannels()
            sample_rate = wav_file.getframerate()
            sample_width = wav_file.getsampwidth()
            frame_count = wav_file.getnframes()
            raw = wav_file.readframes(frame_count)
    except wave.Error as error:
        raise RuntimeError(
            f"{path} is not a PCM WAV file. Re-export it as 16-bit or 24-bit PCM WAV before running the pipeline."
        ) from error

    waveform = _decode_pcm_bytes(raw, sample_width).view(-1, channels).transpose(0, 1).contiguous()
    if mono and waveform.size(0) > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    if sample_rate != target_sample_rate:
        waveform = torchaudio.functional.resample(waveform, sample_rate, target_sample_rate)
        sample_rate = target_sample_rate

    return normalize_waveform(waveform), sample_rate


def save_audio(path: str, waveform: torch.Tensor, sample_rate: int = 22050) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    if waveform.ndim == 1:
        waveform = waveform.unsqueeze(0)

    waveform = waveform.detach().cpu().clamp(-1.0, 1.0)
    int_waveform = (waveform * 32767.0).round().to(torch.int16)

    with contextlib.closing(wave.open(path, "wb")) as wav_file:
        wav_file.setnchannels(int_waveform.size(0))
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(int_waveform.transpose(0, 1).contiguous().numpy().tobytes())


def waveform_duration_seconds(waveform: torch.Tensor, sample_rate: int) -> float:
    return waveform.size(-1) / float(sample_rate)


def match_waveform_duration(
    waveform: torch.Tensor,
    sample_rate: int,
    target_duration_seconds: float | None,
    min_duration_seconds: float = 0.05,
) -> torch.Tensor:
    if target_duration_seconds is None:
        return waveform

    target_samples = int(round(max(min_duration_seconds, target_duration_seconds) * sample_rate))
    if target_samples <= 0:
        return waveform

    if waveform.ndim == 1:
        waveform = waveform.unsqueeze(0)
    if waveform.size(-1) == target_samples:
        return waveform
    if waveform.size(-1) == 0:
        return torch.zeros((waveform.size(0), target_samples), dtype=waveform.dtype, device=waveform.device)

    resized = F.interpolate(
        waveform.unsqueeze(0),
        size=target_samples,
        mode="linear",
        align_corners=False,
    ).squeeze(0)
    return normalize_waveform(resized)


def spectral_subtraction(
    waveform: torch.Tensor,
    sample_rate: int,
    noise_seconds: float = 0.75,
    n_fft: int = 1024,
    hop_length: int = 256,
    reduction_strength: float = 1.25,
    spectral_floor: float = 0.02,
) -> torch.Tensor:
    if waveform.ndim == 2:
        waveform = waveform.mean(dim=0)

    window = torch.hann_window(n_fft, device=waveform.device)
    stft = torch.stft(
        waveform,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=n_fft,
        window=window,
        return_complex=True,
    )

    noise_frames = max(1, int(noise_seconds * sample_rate / hop_length))
    noise_mag = stft[:, :noise_frames].abs().mean(dim=1, keepdim=True)
    clean_mag = (stft.abs() - reduction_strength * noise_mag).clamp_min(0.0)
    floor_mag = noise_mag * spectral_floor
    clean_mag = torch.maximum(clean_mag, floor_mag)
    clean_stft = clean_mag * torch.exp(1j * torch.angle(stft))
    cleaned = torch.istft(
        clean_stft,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=n_fft,
        window=window,
        length=waveform.numel(),
    )
    return normalize_waveform(cleaned.unsqueeze(0))


def compute_log_mel(
    waveform: torch.Tensor,
    sample_rate: int,
    n_mels: int = 80,
    n_fft: int = 400,
    hop_length: int = 160,
) -> torch.Tensor:
    if waveform.ndim == 2:
        waveform = waveform.mean(dim=0)

    transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=sample_rate,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=n_fft,
        n_mels=n_mels,
        center=True,
        power=2.0,
    )
    mel = transform(waveform)
    mel = torch.log(mel.clamp_min(1e-6))
    return mel.transpose(0, 1).contiguous()


def compute_lfcc(
    waveform: torch.Tensor,
    sample_rate: int,
    n_lfcc: int = 60,
    n_fft: int = 512,
    hop_length: int = 160,
) -> torch.Tensor:
    if waveform.ndim == 2:
        waveform = waveform.mean(dim=0)

    transform = torchaudio.transforms.LFCC(
        sample_rate=sample_rate,
        n_filter=128,
        n_lfcc=n_lfcc,
        speckwargs={
            "n_fft": n_fft,
            "hop_length": hop_length,
            "win_length": n_fft,
            "power": 2.0,
        },
    )
    lfcc = transform(waveform.unsqueeze(0)).squeeze(0)
    return lfcc.transpose(0, 1).contiguous()


def segment_audio(
    waveform: torch.Tensor,
    sample_rate: int,
    window_seconds: float = 30.0,
    hop_seconds: float = 30.0,
) -> list[tuple[int, torch.Tensor]]:
    if waveform.ndim == 2:
        waveform = waveform.mean(dim=0)

    window = max(1, int(window_seconds * sample_rate))
    hop = max(1, int(hop_seconds * sample_rate))
    segments: list[tuple[int, torch.Tensor]] = []
    total = waveform.numel()

    for start in range(0, total, hop):
        end = min(total, start + window)
        chunk = waveform[start:end]
        if chunk.numel() == 0:
            continue
        if chunk.numel() < window:
            chunk = F.pad(chunk, (0, window - chunk.numel()))
        segments.append((start, chunk))
        if end >= total:
            break
    return segments


def interpolate_1d(values: torch.Tensor, target_length: int) -> torch.Tensor:
    if values.ndim == 1:
        values = values.unsqueeze(0).unsqueeze(0)
    elif values.ndim == 2:
        values = values.unsqueeze(1)

    resized = F.interpolate(values, size=target_length, mode="linear", align_corners=False)
    return resized.squeeze(0).squeeze(0)


def frames_to_samples(frame_count: int, hop_length: int) -> int:
    return frame_count * hop_length


def samples_to_seconds(sample_count: int, sample_rate: int) -> float:
    return sample_count / float(sample_rate)


def seconds_to_samples(seconds: float, sample_rate: int) -> int:
    return int(round(seconds * sample_rate))


def rms_energy(waveform: torch.Tensor) -> float:
    if waveform.ndim == 2:
        waveform = waveform.mean(dim=0)
    return math.sqrt(torch.mean(waveform.pow(2)).item() + 1e-12)

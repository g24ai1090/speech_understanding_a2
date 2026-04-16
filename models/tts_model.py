import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio


def build_symbol_table(texts: str | list[str]) -> dict[str, int]:
    if isinstance(texts, str):
        texts = [texts]

    symbols = sorted({symbol for text in texts for symbol in text})
    return {symbol: index + 1 for index, symbol in enumerate(symbols)}


def text_to_tensor(text: str, symbol_table: dict[str, int]) -> torch.Tensor:
    token_ids = [symbol_table[symbol] for symbol in text if symbol in symbol_table]
    return torch.tensor(token_ids, dtype=torch.long)


def fit_token_durations(token_ids: torch.Tensor, total_frames: int, minimum_duration: int = 1) -> torch.Tensor:
    if token_ids.ndim == 2:
        batches = [
            fit_token_durations(token_ids[batch_index], total_frames, minimum_duration=minimum_duration)
            for batch_index in range(token_ids.size(0))
        ]
        return torch.stack(batches, dim=0)

    token_count = max(1, int(token_ids.numel()))
    total_frames = max(token_count * minimum_duration, int(total_frames))
    base = total_frames // token_count
    remainder = total_frames % token_count
    durations = torch.full((token_count,), fill_value=max(minimum_duration, base), dtype=torch.long)

    if base < minimum_duration:
        durations.fill_(minimum_duration)
        extra = total_frames - int(durations.sum().item())
        for index in range(max(0, extra)):
            durations[index % token_count] += 1
    else:
        durations[:remainder] += 1
    return durations


class LengthRegulator(nn.Module):
    def forward(self, hidden_states: torch.Tensor, durations: torch.Tensor) -> torch.Tensor:
        expanded_batches = []
        max_length = 0

        for batch_index in range(hidden_states.size(0)):
            expanded_frames = []
            for token_index in range(hidden_states.size(1)):
                repeat = max(1, int(durations[batch_index, token_index].item()))
                expanded_frames.append(hidden_states[batch_index, token_index].unsqueeze(0).repeat(repeat, 1))
            expanded = torch.cat(expanded_frames, dim=0)
            expanded_batches.append(expanded)
            max_length = max(max_length, expanded.size(0))

        padded = []
        for expanded in expanded_batches:
            if expanded.size(0) < max_length:
                expanded = F.pad(expanded, (0, 0, 0, max_length - expanded.size(0)))
            padded.append(expanded)
        return torch.stack(padded, dim=0)


class SimpleConditionedTTS(nn.Module):
    def __init__(
        self,
        vocab_size: int = 256,
        speaker_dim: int = 256,
        hidden_dim: int = 256,
        mel_dim: int = 80,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, hidden_dim)
        self.speaker_projection = nn.Linear(speaker_dim, hidden_dim)
        self.prosody_projection = nn.Linear(2, hidden_dim)
        self.length_regulator = LengthRegulator()
        self.decoder = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )
        self.mel_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, mel_dim),
        )

    def forward(
        self,
        token_ids: torch.Tensor,
        durations: torch.Tensor,
        speaker_embedding: torch.Tensor,
        pitch: torch.Tensor,
        energy: torch.Tensor,
    ) -> torch.Tensor:
        token_hidden = self.token_embedding(token_ids)
        expanded = self.length_regulator(token_hidden, durations)

        if speaker_embedding.ndim == 1:
            speaker_embedding = speaker_embedding.unsqueeze(0)
        expanded = expanded + self.speaker_projection(speaker_embedding).unsqueeze(1)

        target_length = expanded.size(1)
        pitch = _match_length(pitch, target_length)
        energy = _match_length(energy, target_length)
        prosody = torch.stack([pitch, energy], dim=-1)
        expanded = expanded + self.prosody_projection(prosody)

        decoded, _ = self.decoder(expanded)
        return self.mel_head(decoded)


def _match_length(contour: torch.Tensor, target_length: int) -> torch.Tensor:
    if contour.ndim == 1:
        contour = contour.unsqueeze(0)
    contour = contour.unsqueeze(1)
    resized = F.interpolate(contour, size=target_length, mode="linear", align_corners=False)
    return resized.squeeze(1)


def default_durations(token_ids: torch.Tensor, frames_per_token: int = 6) -> torch.Tensor:
    return torch.full_like(token_ids, fill_value=frames_per_token)


def mel_to_waveform(
    mel: torch.Tensor,
    sample_rate: int = 22050,
    n_fft: int = 400,
    hop_length: int = 160,
    n_mels: int = 80,
) -> torch.Tensor:
    if mel.ndim == 3:
        mel = mel[0]

    mel = mel.transpose(0, 1)
    mel = torch.exp(mel).clamp_min(1e-6)

    try:
        inverse_mel = torchaudio.transforms.InverseMelScale(
            n_stft=n_fft // 2 + 1,
            n_mels=n_mels,
            sample_rate=sample_rate,
            driver="gelsd",
        )
        magnitude = inverse_mel(mel)
    except RuntimeError:
        n_fft = 1024
        hop_length = 256
        inverse_mel = torchaudio.transforms.InverseMelScale(
            n_stft=n_fft // 2 + 1,
            n_mels=n_mels,
            sample_rate=sample_rate,
            driver="gelsd",
        )
        magnitude = inverse_mel(mel)

    griffin_lim = torchaudio.transforms.GriffinLim(
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=n_fft,
        power=1.0,
    )
    waveform = griffin_lim(magnitude)
    return waveform.unsqueeze(0)


SimpleTTS = SimpleConditionedTTS

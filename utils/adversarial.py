import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.audio_utils import compute_log_mel
from utils.metrics import snr_db


class WaveformLIDWrapper(nn.Module):
    def __init__(self, lid_model: nn.Module, sample_rate: int = 16000, n_mels: int = 80):
        super().__init__()
        self.lid_model = lid_model
        self.sample_rate = sample_rate
        self.n_mels = n_mels

    def forward(self, waveform: torch.Tensor):
        if waveform.ndim == 1:
            waveform = waveform.unsqueeze(0)
        features = compute_log_mel(waveform, sample_rate=self.sample_rate, n_mels=self.n_mels).unsqueeze(0)
        return self.lid_model(features)


def fgsm_attack(
    model: nn.Module,
    waveform: torch.Tensor,
    frame_labels: torch.Tensor,
    epsilon: float,
    source_label: int | None = None,
    target_label: int | None = None,
) -> torch.Tensor:
    adversarial = waveform.clone().detach().requires_grad_(True)
    outputs = model(adversarial)
    logits = outputs.frame_logits[0]
    labels = _align_frame_labels(frame_labels, logits.size(0)).to(logits.device)
    mask = labels.ge(0)
    if source_label is not None:
        mask = mask & labels.eq(source_label)
    if not mask.any():
        return waveform.detach()

    if target_label is None:
        loss = nn.CrossEntropyLoss()(logits[mask], labels[mask])
        direction = 1.0
    else:
        target = torch.full_like(labels[mask], fill_value=target_label)
        loss = nn.CrossEntropyLoss()(logits[mask], target)
        direction = -1.0
    loss.backward()
    perturbed = adversarial + direction * epsilon * adversarial.grad.sign()
    return perturbed.detach().clamp(-1.0, 1.0)


def _align_frame_labels(frame_labels: torch.Tensor, target_length: int) -> torch.Tensor:
    if frame_labels.numel() == target_length:
        return frame_labels.long()
    labels = frame_labels.float().view(1, 1, -1)
    resized = F.interpolate(labels, size=target_length, mode="nearest").view(-1)
    return resized.long()


def find_minimum_epsilon(
    model: nn.Module,
    waveform: torch.Tensor,
    frame_labels: torch.Tensor,
    epsilon_values: list[float],
    minimum_snr_db: float = 40.0,
    source_label: int = 1,
    target_label: int = 0,
    minimum_success_rate: float = 0.5,
) -> dict[str, float | None]:
    clean_logits = model(waveform).frame_logits[0]
    clean_predictions = clean_logits.argmax(dim=-1)
    aligned_labels = _align_frame_labels(frame_labels, clean_logits.size(0)).to(clean_predictions.device)
    source_mask = aligned_labels.eq(source_label)
    source_frame_count = int(source_mask.sum().item())
    if source_frame_count == 0:
        return {"epsilon": None, "snr_db": None, "flip_rate": 0.0, "source_frame_count": 0}

    for epsilon in epsilon_values:
        adversarial = fgsm_attack(
            model,
            waveform,
            frame_labels,
            epsilon,
            source_label=source_label,
            target_label=target_label,
        )
        adversarial_predictions = model(adversarial).frame_logits[0].argmax(dim=-1)
        overlap = min(clean_predictions.numel(), adversarial_predictions.numel(), aligned_labels.numel())
        mask = source_mask[:overlap]
        if not mask.any():
            continue
        target_success = adversarial_predictions[:overlap][mask].eq(target_label).float().mean().item()
        current_snr = snr_db(waveform, adversarial)
        if target_success >= minimum_success_rate and current_snr >= minimum_snr_db:
            return {
                "epsilon": epsilon,
                "snr_db": current_snr,
                "flip_rate": target_success,
                "source_frame_count": source_frame_count,
            }
    return {"epsilon": None, "snr_db": None, "flip_rate": 0.0, "source_frame_count": source_frame_count}

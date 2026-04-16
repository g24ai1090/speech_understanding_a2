from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 5, dropout: float = 0.1):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, padding=kernel_size // 2)
        self.norm = nn.BatchNorm1d(out_channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.norm(x)
        x = F.gelu(x)
        return self.dropout(x)


@dataclass
class MultiHeadLIDOutput:
    frame_logits: torch.Tensor
    utterance_logits: torch.Tensor
    switch_logits: torch.Tensor
    hidden_states: torch.Tensor


class MultiHeadLIDModel(nn.Module):
    def __init__(
        self,
        input_dim: int = 80,
        hidden_dim: int = 192,
        num_layers: int = 2,
        num_languages: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.frontend = nn.Sequential(
            ConvBlock(input_dim, hidden_dim, dropout=dropout),
            ConvBlock(hidden_dim, hidden_dim, dropout=dropout),
        )
        self.encoder = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        encoder_dim = hidden_dim * 2
        self.frame_head = nn.Linear(encoder_dim, num_languages)
        self.utterance_head = nn.Sequential(
            nn.Linear(encoder_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_languages),
        )
        self.switch_head = nn.Sequential(
            nn.Linear(encoder_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, features: torch.Tensor) -> MultiHeadLIDOutput:
        x = features.transpose(1, 2)
        x = self.frontend(x)
        x = x.transpose(1, 2)
        encoded, _ = self.encoder(x)

        frame_logits = self.frame_head(encoded)
        stats = torch.cat([encoded.mean(dim=1), encoded.amax(dim=1)], dim=-1)
        utterance_logits = self.utterance_head(stats)

        delta = torch.zeros_like(encoded)
        delta[:, 1:] = torch.abs(encoded[:, 1:] - encoded[:, :-1])
        switch_logits = self.switch_head(torch.cat([encoded, delta], dim=-1))
        return MultiHeadLIDOutput(
            frame_logits=frame_logits,
            utterance_logits=utterance_logits,
            switch_logits=switch_logits,
            hidden_states=encoded,
        )


def _select_valid_frames(logits: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
    flat_logits = logits.reshape(-1, logits.size(-1))
    flat_labels = labels.reshape(-1)
    valid = flat_labels.ge(0)
    if mask is not None:
        valid = valid & mask.reshape(-1).bool()
    return flat_logits[valid], flat_labels[valid]


def compute_lid_loss(
    outputs: MultiHeadLIDOutput,
    frame_labels: torch.Tensor,
    utterance_labels: torch.Tensor | None = None,
    switch_labels: torch.Tensor | None = None,
    frame_mask: torch.Tensor | None = None,
    frame_class_weights: torch.Tensor | None = None,
    utterance_class_weights: torch.Tensor | None = None,
    switch_class_weights: torch.Tensor | None = None,
    frame_weight: float = 1.0,
    utterance_weight: float = 0.25,
    switch_weight: float = 0.2,
) -> dict[str, torch.Tensor]:
    loss_dict: dict[str, torch.Tensor] = {}

    valid_frame_logits, valid_frame_labels = _select_valid_frames(outputs.frame_logits, frame_labels, frame_mask)
    loss_dict["frame_loss"] = F.cross_entropy(
        valid_frame_logits,
        valid_frame_labels,
        weight=frame_class_weights,
    )
    total = frame_weight * loss_dict["frame_loss"]

    if utterance_labels is not None:
        loss_dict["utterance_loss"] = F.cross_entropy(
            outputs.utterance_logits,
            utterance_labels,
            weight=utterance_class_weights,
        )
        total = total + utterance_weight * loss_dict["utterance_loss"]

    if switch_labels is not None:
        valid_switch_logits, valid_switch_labels = _select_valid_frames(outputs.switch_logits, switch_labels, frame_mask)
        if valid_switch_labels.numel() > 0:
            loss_dict["switch_loss"] = F.cross_entropy(
                valid_switch_logits,
                valid_switch_labels,
                weight=switch_class_weights,
            )
            total = total + switch_weight * loss_dict["switch_loss"]

    loss_dict["loss"] = total
    return loss_dict


def predict_frame_labels(outputs: MultiHeadLIDOutput) -> torch.Tensor:
    return outputs.frame_logits.argmax(dim=-1)


LIDModel = MultiHeadLIDModel

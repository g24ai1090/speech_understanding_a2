import torch
import torch.nn as nn
import torch.nn.functional as F


class SpeakerEncoder(nn.Module):
    def __init__(self, input_dim: int = 80, hidden_dim: int = 256, embedding_dim: int = 256, dropout: float = 0.1):
        super().__init__()
        self.prenet = nn.Sequential(
            nn.Conv1d(input_dim, hidden_dim, kernel_size=5, padding=2),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.encoder = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            dropout=dropout,
        )
        self.projection = nn.Linear(hidden_dim, embedding_dim)

    def forward(self, mel_features: torch.Tensor) -> torch.Tensor:
        x = mel_features.transpose(1, 2)
        x = self.prenet(x)
        x = x.transpose(1, 2)
        _, hidden = self.encoder(x)
        embedding = self.projection(hidden[-1])
        return F.normalize(embedding, dim=-1)

import torch
import torch.nn as nn
import torch.nn.functional as F


class AttentiveStatsPooling(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weights = torch.softmax(self.attention(x).squeeze(-1), dim=-1).unsqueeze(-1)
        mean = torch.sum(weights * x, dim=1)
        variance = torch.sum(weights * (x - mean.unsqueeze(1)).pow(2), dim=1).clamp_min(1e-6)
        std = torch.sqrt(variance)
        return torch.cat([mean, std], dim=-1)


class AntiSpoofCM(nn.Module):
    def __init__(self, input_dim: int = 60, hidden_dim: int = 160, dropout: float = 0.2):
        super().__init__()
        self.feature_net = nn.Sequential(
            nn.Conv1d(input_dim, hidden_dim, kernel_size=5, padding=2),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=5, padding=2),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.encoder = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )
        self.pool = AttentiveStatsPooling(hidden_dim * 2)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        x = features.transpose(1, 2)
        x = self.feature_net(x)
        x = x.transpose(1, 2)
        x, _ = self.encoder(x)
        pooled = self.pool(x)
        return self.classifier(pooled)


AntiSpoof = AntiSpoofCM

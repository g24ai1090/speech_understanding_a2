import math
import re

import torch


TOKEN_PATTERN = re.compile(r"[\u0900-\u097F]+|[A-Za-z0-9']+")


def _tokenize(text: str) -> list[str]:
    return TOKEN_PATTERN.findall(text.lower())


def compute_wer(reference: str, hypothesis: str) -> float:
    ref_tokens = _tokenize(reference)
    hyp_tokens = _tokenize(hypothesis)

    rows = len(ref_tokens) + 1
    cols = len(hyp_tokens) + 1
    dp = [[0] * cols for _ in range(rows)]

    for index in range(rows):
        dp[index][0] = index
    for index in range(cols):
        dp[0][index] = index

    for row in range(1, rows):
        for col in range(1, cols):
            substitution_cost = 0 if ref_tokens[row - 1] == hyp_tokens[col - 1] else 1
            dp[row][col] = min(
                dp[row - 1][col] + 1,
                dp[row][col - 1] + 1,
                dp[row - 1][col - 1] + substitution_cost,
            )

    return dp[-1][-1] / max(1, len(ref_tokens))


def frame_f1_score(targets: torch.Tensor, predictions: torch.Tensor, num_classes: int = 2, ignore_index: int = -100) -> dict[str, float]:
    targets = targets.reshape(-1)
    predictions = predictions.reshape(-1)
    valid = targets.ne(ignore_index)
    targets = targets[valid]
    predictions = predictions[valid]

    per_class = {}
    macro_f1 = 0.0
    for class_index in range(num_classes):
        true_positive = ((predictions == class_index) & (targets == class_index)).sum().item()
        false_positive = ((predictions == class_index) & (targets != class_index)).sum().item()
        false_negative = ((predictions != class_index) & (targets == class_index)).sum().item()

        precision = true_positive / max(1, true_positive + false_positive)
        recall = true_positive / max(1, true_positive + false_negative)
        f1 = 0.0 if precision + recall == 0 else 2.0 * precision * recall / (precision + recall)
        per_class[f"class_{class_index}_f1"] = f1
        macro_f1 += f1

    per_class["macro_f1"] = macro_f1 / max(1, num_classes)
    return per_class


def compute_eer(labels: torch.Tensor, scores: torch.Tensor) -> float:
    labels = labels.detach().cpu().float()
    scores = scores.detach().cpu().float()

    thresholds = torch.unique(scores).sort().values
    thresholds = torch.cat([thresholds[:1] - 1e-6, thresholds, thresholds[-1:] + 1e-6])

    eer = 1.0
    for threshold in thresholds:
        predictions = (scores >= threshold).float()
        false_accept = ((predictions == 1) & (labels == 0)).sum().item() / max(1, int((labels == 0).sum().item()))
        false_reject = ((predictions == 0) & (labels == 1)).sum().item() / max(1, int((labels == 1).sum().item()))
        if abs(false_accept - false_reject) < abs(eer - false_accept):
            eer = 0.5 * (false_accept + false_reject)
    return float(eer)


def _dct_matrix(num_bins: int, num_coeffs: int, device: torch.device) -> torch.Tensor:
    n = torch.arange(num_bins, device=device).float()
    k = torch.arange(num_coeffs, device=device).float().unsqueeze(1)
    matrix = torch.cos(math.pi / num_bins * (n + 0.5) * k)
    matrix[0] = matrix[0] / math.sqrt(2.0)
    return matrix * math.sqrt(2.0 / num_bins)


def compute_mcd(mel_a: torch.Tensor, mel_b: torch.Tensor, num_coeffs: int = 13) -> float:
    length = min(mel_a.size(0), mel_b.size(0))
    mel_a = mel_a[:length].float()
    mel_b = mel_b[:length].float()

    dct = _dct_matrix(mel_a.size(-1), num_coeffs, mel_a.device)
    cep_a = mel_a @ dct.transpose(0, 1)
    cep_b = mel_b @ dct.transpose(0, 1)
    diff = cep_a[:, 1:] - cep_b[:, 1:]
    distortion = (10.0 / math.log(10.0)) * math.sqrt(2.0) * torch.sqrt(diff.pow(2).sum(dim=-1).clamp_min(1e-9))
    return distortion.mean().item()


def switch_boundary_precision(
    reference_boundaries_sec: list[float],
    predicted_boundaries_sec: list[float],
    tolerance_ms: float = 200.0,
) -> float:
    if not predicted_boundaries_sec:
        return 0.0

    tolerance = tolerance_ms / 1000.0
    matched = 0
    used: set[int] = set()
    for prediction in predicted_boundaries_sec:
        for index, boundary in enumerate(reference_boundaries_sec):
            if index in used:
                continue
            if abs(prediction - boundary) <= tolerance:
                matched += 1
                used.add(index)
                break
    return matched / max(1, len(predicted_boundaries_sec))


def snr_db(clean: torch.Tensor, perturbed: torch.Tensor) -> float:
    signal_power = clean.pow(2).mean().item()
    noise_power = (perturbed - clean).pow(2).mean().clamp_min(1e-12).item()
    return 10.0 * math.log10(signal_power / noise_power)

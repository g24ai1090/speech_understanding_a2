import torch
import torch.nn.functional as F
import torchaudio


def extract_pitch_and_energy(
    waveform: torch.Tensor,
    sample_rate: int,
    frame_time: float = 0.02,
    rms_frame_length: int = 400,
    rms_hop_length: int = 160,
) -> tuple[torch.Tensor, torch.Tensor]:
    if waveform.ndim == 2:
        waveform = waveform.mean(dim=0, keepdim=True)
    else:
        waveform = waveform.unsqueeze(0)

    pitch = torchaudio.functional.detect_pitch_frequency(
        waveform,
        sample_rate=sample_rate,
        frame_time=frame_time,
        win_length=5,
        freq_low=70,
        freq_high=400,
    ).squeeze(0)

    padding = max(0, rms_frame_length - waveform.size(-1))
    if padding > 0:
        waveform = F.pad(waveform, (0, padding))
    frames = waveform.unfold(-1, rms_frame_length, rms_hop_length)
    energy = torch.sqrt(frames.pow(2).mean(dim=-1).clamp_min(1e-9)).squeeze(0)

    target_length = min(pitch.numel(), energy.numel())
    return pitch[:target_length], energy[:target_length]


def _prepare_sequence(sequence: torch.Tensor, reduction_factor: int) -> torch.Tensor:
    if sequence.ndim == 1:
        sequence = sequence.unsqueeze(-1)
    if sequence.ndim != 2:
        raise ValueError(f"Expected a 1D or 2D sequence for DTW, received shape {tuple(sequence.shape)}.")

    sequence = sequence.transpose(0, 1).unsqueeze(0)
    if reduction_factor > 1:
        sequence = F.avg_pool1d(sequence, kernel_size=reduction_factor, stride=reduction_factor, ceil_mode=True)
    return sequence.squeeze(0).transpose(0, 1).contiguous()


def dynamic_time_warping(
    source: torch.Tensor,
    target: torch.Tensor,
    band_radius: int = 64,
    reduction_factor: int = 4,
) -> tuple[float, list[tuple[int, int]]]:
    source = _prepare_sequence(source, reduction_factor)
    target = _prepare_sequence(target, reduction_factor)
    source_length = source.size(0)
    target_length = target.size(0)

    cost = torch.full((source_length + 1, target_length + 1), float("inf"))
    cost[0, 0] = 0.0
    backpointer: dict[tuple[int, int], tuple[int, int]] = {}

    for source_index in range(1, source_length + 1):
        start = max(1, source_index - band_radius)
        end = min(target_length + 1, source_index + band_radius + 1)
        for target_index in range(start, end):
            frame_cost = torch.norm(source[source_index - 1] - target[target_index - 1], p=1).item()
            candidates = [
                (cost[source_index - 1, target_index].item(), (source_index - 1, target_index)),
                (cost[source_index, target_index - 1].item(), (source_index, target_index - 1)),
                (cost[source_index - 1, target_index - 1].item(), (source_index - 1, target_index - 1)),
            ]
            best_previous_cost, best_previous = min(candidates, key=lambda item: item[0])
            cost[source_index, target_index] = frame_cost + best_previous_cost
            backpointer[(source_index, target_index)] = best_previous

    path: list[tuple[int, int]] = []
    cursor = (source_length, target_length)
    while cursor in backpointer and cursor != (0, 0):
        source_index, target_index = cursor
        if source_index > 0 and target_index > 0:
            path.append((source_index - 1, target_index - 1))
        cursor = backpointer[cursor]
    path.reverse()

    expanded_path = [
        (source_index * reduction_factor, target_index * reduction_factor)
        for source_index, target_index in path
    ]
    return cost[source_length, target_length].item(), expanded_path


def warp_prosody(
    reference_pitch: torch.Tensor,
    reference_energy: torch.Tensor,
    target_pitch: torch.Tensor,
    target_energy: torch.Tensor,
    band_radius: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    reference = torch.stack([reference_pitch, reference_energy], dim=-1)
    target = torch.stack([target_pitch, target_energy], dim=-1)
    _, path = dynamic_time_warping(reference, target, band_radius=band_radius)

    warped_pitch = torch.zeros_like(target_pitch)
    warped_energy = torch.zeros_like(target_energy)
    counts = torch.zeros_like(target_pitch)

    for reference_index, target_index in path:
        if reference_index >= reference_pitch.numel() or target_index >= target_pitch.numel():
            continue
        warped_pitch[target_index] += reference_pitch[reference_index]
        warped_energy[target_index] += reference_energy[reference_index]
        counts[target_index] += 1.0

    valid = counts > 0
    if valid.any():
        warped_pitch[valid] = warped_pitch[valid] / counts[valid]
        warped_energy[valid] = warped_energy[valid] / counts[valid]

    warped_pitch = torch.where(valid, warped_pitch, target_pitch)
    warped_energy = torch.where(valid, warped_energy, target_energy)
    return warped_pitch, warped_energy

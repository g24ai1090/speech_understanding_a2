import argparse
import os
import sys


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from utils.audio_utils import load_audio, save_audio


def main():
    parser = argparse.ArgumentParser(description="Trim a WAV file to an exact duration in seconds.")
    parser.add_argument("--input-audio", default="data/student_voice_ref.wav")
    parser.add_argument("--output-audio", default="data/student_voice_ref.wav")
    parser.add_argument("--duration-seconds", type=float, default=60.0)
    parser.add_argument("--sample-rate", type=int, default=16000)
    args = parser.parse_args()

    waveform, sample_rate = load_audio(args.input_audio, target_sample_rate=args.sample_rate, mono=True)
    target_samples = int(round(args.duration_seconds * sample_rate))
    trimmed = waveform[:, :target_samples]
    save_audio(args.output_audio, trimmed, sample_rate)
    print(
        {
            "input_audio": args.input_audio,
            "output_audio": args.output_audio,
            "sample_rate": sample_rate,
            "duration_seconds": trimmed.size(-1) / float(sample_rate),
        }
    )


if __name__ == "__main__":
    main()

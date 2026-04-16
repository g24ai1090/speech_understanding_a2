import argparse
import json
import os
import wave


DEFAULT_SOURCE_URL = "https://www.youtube.com/watch?v=ZPUtA3W-7_I"
DEFAULT_SOURCE_TITLE = "Narendra Modi: Prime Minister of India - Power, Democracy, War & Peace | Lex Fridman Podcast #460"
DEFAULT_ALLOWED_START = "02:20:00"
DEFAULT_ALLOWED_END = "02:54:00"
DEFAULT_SEGMENT_START = "02:21:42"
DEFAULT_SEGMENT_DURATION_SECONDS = 600


def parse_timecode(value: str) -> float:
    parts = value.split(":")
    if len(parts) == 1:
        return float(parts[0])
    if len(parts) == 2:
        minutes, seconds = parts
        return int(minutes) * 60 + float(seconds)
    if len(parts) == 3:
        hours, minutes, seconds = parts
        return int(hours) * 3600 + int(minutes) * 60 + float(seconds)
    raise ValueError(f"Unsupported timecode: {value}")


def format_timecode(total_seconds: float) -> str:
    rounded = int(round(total_seconds))
    hours = rounded // 3600
    minutes = (rounded % 3600) // 60
    seconds = rounded % 60
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def extract_segment(
    input_wav: str,
    output_wav: str,
    start_seconds: float,
    end_seconds: float,
) -> dict[str, object]:
    with wave.open(input_wav, "rb") as source:
        channels = source.getnchannels()
        sample_width = source.getsampwidth()
        sample_rate = source.getframerate()
        total_frames = source.getnframes()
        total_duration = total_frames / float(sample_rate)

        if start_seconds < 0 or end_seconds <= start_seconds:
            raise ValueError("Invalid segment boundaries.")
        if end_seconds > total_duration:
            raise ValueError(
                f"Requested end time {format_timecode(end_seconds)} exceeds source duration {format_timecode(total_duration)}."
            )

        start_frame = int(round(start_seconds * sample_rate))
        end_frame = int(round(end_seconds * sample_rate))
        frame_count = max(0, end_frame - start_frame)

        source.setpos(start_frame)
        frames = source.readframes(frame_count)

    os.makedirs(os.path.dirname(output_wav) or ".", exist_ok=True)
    with wave.open(output_wav, "wb") as target:
        target.setnchannels(channels)
        target.setsampwidth(sample_width)
        target.setframerate(sample_rate)
        target.writeframes(frames)

    return {
        "channels": channels,
        "sample_width_bytes": sample_width,
        "sample_rate": sample_rate,
        "frame_count": frame_count,
        "duration_seconds": frame_count / float(sample_rate),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Extract the assignment 2 ten-minute segment from a local PCM WAV downloaded from the approved YouTube source."
    )
    parser.add_argument("--input-wav", required=True, help="Path to the full source audio as PCM WAV.")
    parser.add_argument("--output-wav", default="data/original_segment.wav", help="Output WAV path for the extracted segment.")
    parser.add_argument("--start", default=DEFAULT_SEGMENT_START, help="Segment start timecode. Default: 02:21:42")
    parser.add_argument("--duration", type=float, default=DEFAULT_SEGMENT_DURATION_SECONDS, help="Segment duration in seconds. Default: 600")
    parser.add_argument("--allowed-start", default=DEFAULT_ALLOWED_START, help="Earliest allowed start of the source window.")
    parser.add_argument("--allowed-end", default=DEFAULT_ALLOWED_END, help="Latest allowed end of the source window.")
    parser.add_argument(
        "--metadata-out",
        default="data/original_segment_metadata.json",
        help="JSON file storing the chosen segment metadata.",
    )
    args = parser.parse_args()

    start_seconds = parse_timecode(args.start)
    end_seconds = start_seconds + args.duration
    allowed_start_seconds = parse_timecode(args.allowed_start)
    allowed_end_seconds = parse_timecode(args.allowed_end)

    if start_seconds < allowed_start_seconds or end_seconds > allowed_end_seconds:
        raise ValueError(
            "Selected segment must lie entirely inside the approved source window "
            f"{args.allowed_start} to {args.allowed_end}."
        )

    extraction_info = extract_segment(
        input_wav=args.input_wav,
        output_wav=args.output_wav,
        start_seconds=start_seconds,
        end_seconds=end_seconds,
    )

    metadata = {
        "source_url": DEFAULT_SOURCE_URL,
        "source_title": DEFAULT_SOURCE_TITLE,
        "approved_window_start": args.allowed_start,
        "approved_window_end": args.allowed_end,
        "selected_start": format_timecode(start_seconds),
        "selected_end": format_timecode(end_seconds),
        "selected_duration_seconds": args.duration,
        "output_wav": args.output_wav,
        "audio_properties": extraction_info,
    }

    os.makedirs(os.path.dirname(args.metadata_out) or ".", exist_ok=True)
    with open(args.metadata_out, "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, ensure_ascii=False, indent=2)

    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

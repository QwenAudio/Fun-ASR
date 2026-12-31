#!/usr/bin/env python3
"""Assign meeting-wide speaker labels to timed sentences or words from separate requests."""

import argparse
from collections import Counter
import json
from pathlib import Path


# Each format has one time base. Only the OpenAI-style words use seconds.
_FIELDS = {
    "sentences": ("begin_time", "end_time", "text"),
    "sentence_info": ("start", "end", "text"),
    "words": ("start", "end", "word"),
}


def _millis(value, seconds=False):
    if seconds and type(value) in (int, float) and value >= 0:
        return round(value * 1000)
    if not seconds and type(value) is int and value >= 0:
        return value
    unit = "seconds" if seconds else "integer milliseconds"
    raise ValueError(f"Expected nonnegative {unit}, got {value!r}")


def _span(row, start_key, end_key, seconds=False):
    if not isinstance(row, dict):
        raise ValueError("Expected an object with start and end times")
    start = _millis(row.get(start_key), seconds)
    end = _millis(row.get(end_key), seconds)
    if start >= end:
        raise ValueError(f"Empty or reversed interval [{start}, {end}) ms")
    return start, end


def _speaker(turns, start, end, sentence):
    # Turns are sorted by start. Count a speaker's overlapping turns only once.
    coverage = Counter()
    right = start
    previous = None
    for left, stop, speaker in turns:
        if left >= end:
            break
        if stop <= start:
            continue
        left, stop = max(start, left), min(end, stop)
        if left < right and speaker != previous:
            return None, "overlap"
        if stop > right:
            coverage[speaker] += stop - max(left, right)
            right, previous = stop, speaker
    if not coverage:
        return None, "uncovered"
    winner, duration = coverage.most_common(1)[0]
    if list(coverage.values()).count(duration) > 1:
        return None, "tie"
    if sentence and len(coverage) > 1:
        return None, "multiple_speakers"
    if end - start - sum(coverage.values()) >= duration:
        return None, "insufficient_coverage"
    return winner, "assigned"


def align_speakers(turns, chunks):
    """Align (offset_ms, response) pairs without relying on request-local IDs."""
    if not isinstance(turns, list):
        raise ValueError("Expected a list of meeting turns")
    timeline = []
    for row in turns:
        start, end = _span(row, "start", "end")
        speaker = row.get("spk")
        if type(speaker) is not int or speaker < 0:
            raise ValueError("Each turn needs a nonnegative integer spk")
        timeline.append((start, end, speaker))
    timeline.sort()

    result = []
    for offset, response in chunks:
        offset = _millis(offset)
        if not isinstance(response, dict) or response.get("error"):
            raise ValueError("Expected a successful transcription response")
        key = next((name for name in _FIELDS if name in response), None)
        if key is None or not isinstance(response[key], list):
            raise ValueError("Expected a top-level sentences, sentence_info or words list")
        begin, finish, label = _FIELDS[key]
        for row in response[key]:
            start, end = _span(row, begin, finish, seconds=key == "words")
            text = row.get(label)
            if not isinstance(text, str):
                raise ValueError(f"Missing text in {key} at offset {offset} ms")
            start += offset
            end += offset
            speaker, status = _speaker(timeline, start, end, sentence=key != "words")
            result.append({
                "start_ms": start, "end_ms": end, "text": text,
                "speaker": speaker, "status": status,
            })
    return sorted(result, key=lambda item: item["start_ms"])


def main():
    """Read a meeting timeline and one or more local JSON files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("turns", type=Path, help="JSON from speaker_diarization.py --turns-json")
    parser.add_argument(
        "--chunk", nargs=2, action="append", required=True, metavar=("OFFSET_MS", "FILE"),
        help="Chunk start in milliseconds and response JSON file. Repeat for each chunk.",
    )
    args = parser.parse_args()
    try:
        turns = json.loads(args.turns.read_text(encoding="utf-8"))
        chunks = [
            (int(offset), json.loads(Path(path).read_text(encoding="utf-8")))
            for offset, path in args.chunk
        ]
        print(json.dumps(align_speakers(turns, chunks), ensure_ascii=False, indent=2))
    except (OSError, ValueError, OverflowError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()

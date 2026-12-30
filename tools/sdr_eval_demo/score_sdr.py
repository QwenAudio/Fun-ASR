#!/usr/bin/env python3
"""Score speaker-attributed ASR: DER, JER, WER, cpWER, and tcpWER."""


import argparse
import json
import math
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

DEFAULT_FRAME_RATE = 100
_INF = 1 << 29


def parse_sdr_output(text: str, time_offset: float = 0.0) -> list[dict]:


    # Convert chunk-relative timestamps to source-audio coordinates.
    segments = []
    pattern = re.compile(r"\[([^\]\|]+)\|(\d+\.?\d*)\s*-\s*(\d+\.?\d*)\](.*)")

    for line in text.strip().split("\n"):
        line = line.strip()
        if not line:
            continue
        m = pattern.match(line)
        if not m:
            continue
        speaker_id = m.group(1)
        start_time = round(float(m.group(2)) + time_offset, 4)
        end_time = round(float(m.group(3)) + time_offset, 4)
        transcript = m.group(4).strip()
        if start_time >= end_time:
            continue
        segments.append({
            "start_time": start_time,
            "end_time": end_time,
            "speaker_id": speaker_id,
            "text": transcript,
        })

    return segments


def _build_no_score_zones(ref_segs: list[dict], collar: float) -> list[tuple]:
    if collar <= 0 or not ref_segs:
        return []
    zones = []
    for seg in ref_segs:
        zones.append((seg["start_time"] - collar, seg["start_time"] + collar))
        zones.append((seg["end_time"] - collar, seg["end_time"] + collar))
    zones.sort()
    merged = [zones[0]]
    for zs, ze in zones[1:]:
        if zs <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], ze))
        else:
            merged.append((zs, ze))
    return merged


def _scoreable_duration(seg_start: float, seg_end: float,
                        no_score: list[tuple]) -> float:
    if not no_score:
        return seg_end - seg_start
    scoreable = 0.0
    t = seg_start
    for zs, ze in no_score:
        if ze <= t:
            continue
        if zs >= seg_end:
            break
        if zs > t:
            scoreable += zs - t
        t = max(t, ze)
    if t < seg_end:
        scoreable += seg_end - t
    return scoreable


def _der_percent(error: float, scored: float) -> float:
    if scored == 0:
        # With no reference speech, distinguish silence from a false alarm.
        return 100.0 if error > 0 else 0.0
    return round(error / scored * 100, 2)


def compute_der_microseg(ref_segs: list[dict], sys_segs: list[dict],
                         duration: float, collar: float = 0.0) -> dict:
    events = []
    for seg in ref_segs:
        events.append((seg["start_time"], "REF_BEG", seg["speaker_id"]))
        events.append((seg["end_time"], "REF_END", seg["speaker_id"]))
    for seg in sys_segs:
        events.append((seg["start_time"], "SYS_BEG", seg["speaker_id"]))
        events.append((seg["end_time"], "SYS_END", seg["speaker_id"]))

    events.sort(key=lambda e: (e[0], 0 if "END" in e[1] else 1))

    ref_active = {}
    sys_active = {}
    spkr_overlap = {}
    no_score = _build_no_score_zones(ref_segs, collar)
    scored_durations = {}
    prev_time = 0.0

    def _active_spks(counter):
        return {k for k, v in counter.items() if v > 0}

    for time, etype, spk in events:
        if time > prev_time:
            # Match speakers on exactly the intervals that contribute to DER.
            # Each distinct event time ends a single interval in both sweeps.
            seg_dur = _scoreable_duration(prev_time, time, no_score)
            scored_durations[time] = seg_dur
            ref_set = _active_spks(ref_active)
            sys_set = _active_spks(sys_active)
            if ref_set and seg_dur > 0:
                for r in ref_set:
                    for s in sys_set:
                        spkr_overlap.setdefault(r, {})
                        spkr_overlap[r][s] = spkr_overlap[r].get(s, 0.0) + seg_dur
            prev_time = time
        if etype == "REF_BEG":
            ref_active[spk] = ref_active.get(spk, 0) + 1
        elif etype == "REF_END":
            ref_active[spk] = ref_active.get(spk, 0) - 1
        elif etype == "SYS_BEG":
            sys_active[spk] = sys_active.get(spk, 0) + 1
        elif etype == "SYS_END":
            sys_active[spk] = sys_active.get(spk, 0) - 1

    ref_spks = sorted(spkr_overlap.keys())
    sys_spks_set = set()
    for r in spkr_overlap:
        sys_spks_set.update(spkr_overlap[r].keys())
    sys_spks = sorted(sys_spks_set)

    spk_map = {}
    if ref_spks and sys_spks:
        overlap_matrix = np.zeros((len(ref_spks), len(sys_spks)))
        for i, r in enumerate(ref_spks):
            for j, s in enumerate(sys_spks):
                overlap_matrix[i, j] = spkr_overlap.get(r, {}).get(s, 0.0)
        ri, si = linear_sum_assignment(-overlap_matrix)
        for r_idx, s_idx in zip(ri, si):
            if overlap_matrix[r_idx, s_idx] > 0:
                spk_map[ref_spks[r_idx]] = sys_spks[s_idx]

    ref_active = {}
    sys_active = {}
    prev_time = 0.0
    scored = miss = fa = spk_err = 0.0

    for time, etype, spk in events:
        if time > prev_time:
            seg_dur = scored_durations[time]
            if seg_dur > 0:
                ref_set = _active_spks(ref_active)
                sys_set = _active_spks(sys_active)
                nref = len(ref_set)
                nsys = len(sys_set)
                scored += seg_dur * nref
                miss += seg_dur * max(nref - nsys, 0)
                fa += seg_dur * max(nsys - nref, 0)
                nmap = sum(1 for r in ref_set
                           if r in spk_map and spk_map[r] in sys_set)
                spk_err += seg_dur * (min(nref, nsys) - nmap)
            prev_time = time
        if etype == "REF_BEG":
            ref_active[spk] = ref_active.get(spk, 0) + 1
        elif etype == "REF_END":
            ref_active[spk] = ref_active.get(spk, 0) - 1
        elif etype == "SYS_BEG":
            sys_active[spk] = sys_active.get(spk, 0) + 1
        elif etype == "SYS_END":
            sys_active[spk] = sys_active.get(spk, 0) - 1

    return {
        "der": _der_percent(miss + fa + spk_err, scored),
        "miss": _der_percent(miss, scored),
        "fa": _der_percent(fa, scored),
        "spk_err": _der_percent(spk_err, scored),
        "scored_s": scored, "miss_s": miss, "fa_s": fa, "spk_err_s": spk_err,
    }


def _frame_ranges(segments: list[dict], duration: float, frame_rate: float):
    """Quantize once, retaining even speakers with no complete scored frames."""
    def frame_position(seconds: float) -> float:
        # Decimal timestamps can land just to either side of an exact frame.
        position = seconds * frame_rate
        nearest = round(position)
        return nearest if abs(position - nearest) < 1e-9 else position

    n_frames = int(frame_position(duration))
    speaker_ids = sorted(set(seg["speaker_id"] for seg in segments))
    spk_to_idx = {spk: i for i, spk in enumerate(speaker_ids)}
    ranges = []
    for seg in segments:
        # Include frame starts in [start_time, end_time), clipped to the chunk.
        bi = max(0, math.ceil(frame_position(seg["start_time"])))
        ei = min(n_frames, math.ceil(frame_position(seg["end_time"])))
        if bi < ei:
            ranges.append((bi, ei, spk_to_idx[seg["speaker_id"]]))
    return n_frames, ranges, speaker_ids


def segments_to_frames(segments: list[dict], duration: float,
                       frame_rate: float = DEFAULT_FRAME_RATE) -> tuple[np.ndarray, list[str]]:
    """Return the dense binary activity matrix for callers needing each frame."""
    n_frames, ranges, speaker_ids = _frame_ranges(segments, duration, frame_rate)
    matrix = np.zeros((n_frames, len(speaker_ids)), dtype=np.int8)
    for bi, ei, speaker in ranges:
        matrix[bi:ei, speaker] = 1
    return matrix, speaker_ids


def _activity_runs(ref_segs, hyp_segs, duration, frame_rate):
    """Share frame boundaries so activity is constant on both sides of each run."""
    n_frames, ref, ref_ids = _frame_ranges(ref_segs, duration, frame_rate)
    _, hyp, hyp_ids = _frame_ranges(hyp_segs, duration, frame_rate)
    boundaries = {0, n_frames}
    for ranges in (ref, hyp):
        for begin, end, _ in ranges:
            boundaries.update((begin, end))
    edges = sorted(boundaries)
    index = {frame: i for i, frame in enumerate(edges)}

    def activity(ranges, speakers):
        matrix = np.zeros((len(edges) - 1, len(speakers)), dtype=np.int8)
        for begin, end, speaker in ranges:
            # Overlapping turns from one speaker still count only once.
            matrix[index[begin]:index[end], speaker] = 1
        return matrix

    return activity(ref, ref_ids), activity(hyp, hyp_ids), np.diff(edges), (ref_ids, hyp_ids)


def compute_jer(ref_matrix: np.ndarray, sys_matrix: np.ndarray,
                frame_counts: np.ndarray | None = None, *,
                speaker_ids: tuple[list, list] | None = None) -> dict:
    """Score binary activity rows and optionally explain the assignment by speaker."""
    n_ref = ref_matrix.shape[1] if ref_matrix.ndim == 2 else 0
    n_sys = sys_matrix.shape[1] if sys_matrix.ndim == 2 else 0
    if n_ref == 0 and n_sys == 0:
        return {"jer": 0.0}
    if n_ref == 0:
        return {"jer": 100.0}
    if n_sys == 0 and speaker_ids is None:
        return {"jer": 100.0, "per_spk_jer": [100.0] * n_ref}
    ref = ref_matrix.astype(np.float64)
    hyp = sys_matrix.astype(np.float64)
    if frame_counts is None:
        sys_durs = hyp.sum(axis=0)
    else:
        # Weight only one factor so the intersection counts each frame once.
        ref *= frame_counts[:, None]
        sys_durs = frame_counts @ hyp
    ref_durs = ref.sum(axis=0)
    intersect = ref.T @ hyp
    union = ref_durs[:, None] + sys_durs[None, :] - intersect
    with np.errstate(divide="ignore", invalid="ignore"):
        jaccard_dist = 1.0 - intersect / union
    jaccard_dist = np.nan_to_num(jaccard_dist, nan=1.0)
    ri, si = linear_sum_assignment(jaccard_dist)
    per_spk = np.ones(n_ref) * 100.0
    for r, s in zip(ri, si):
        per_spk[r] = jaccard_dist[r, s] * 100.0
    result = {"jer": round(float(per_spk.mean()), 2), "per_spk_jer": per_spk.tolist()}
    if speaker_ids is not None:
        ref_ids, hyp_ids = speaker_ids
        # A zero-overlap assignment has the same cost as a miss. Avoid
        # attributing the error to an arbitrary speaker in a tied assignment.
        matches = {r: s for r, s in zip(ri, si) if intersect[r, s] > 0}
        speakers = []
        for r, speaker in enumerate(ref_ids):
            s = matches.get(r)
            speakers.append({
                "reference": speaker,
                "hypothesis": hyp_ids[s] if s is not None else None,
                "reference_frames": int(ref_durs[r]),
                "hypothesis_frames": int(sys_durs[s]) if s is not None else 0,
                "intersection_frames": int(intersect[r, s]) if s is not None else 0,
                "JER": float(per_spk[r]),
            })
        result["speakers"] = speakers
    return result


_CJK_PUNCT = "，。！？、；：""''（）《》【】…—·「」『』〈〉“”‘’"


def _is_cjk(ch: str) -> bool:
    o = ord(ch)
    return (0x4E00 <= o <= 0x9FFF or 0x3400 <= o <= 0x4DBF or
            0xF900 <= o <= 0xFAFF or 0x20000 <= o <= 0x2A6DF or
            0x3040 <= o <= 0x30FF)


def normalize_text(text: str) -> str:
    return text.lower().strip()


def tokenize(text: str, mode: str = "mixed") -> list[str]:


    text = normalize_text(text)
    tokens: list[str] = []
    buf: list[str] = []
    for ch in text:
        if ch.isalnum() and not _is_cjk(ch):
            if mode == "char":
                tokens.append(ch)
            else:
                buf.append(ch)
        elif _is_cjk(ch) and ch != "・":
            if buf:
                tokens.append("".join(buf)); buf = []
            tokens.append(ch)
        else:
            if buf:
                tokens.append("".join(buf)); buf = []
    if buf:
        tokens.append("".join(buf))
    return tokens


def _char_based_intervals(interval: tuple, tokens: list[str]) -> list[tuple]:

    n = len(tokens)
    if n == 0:
        return []
    if n == 1:
        return [interval]
    lens = np.array([max(len(t), 1) for t in tokens], dtype=np.float64)
    ends = np.cumsum(lens)
    total = ends[-1]
    span = (interval[1] - interval[0]) / total
    starts = np.concatenate([[0.0], ends[:-1]])
    return [(interval[0] + span * s, interval[0] + span * e)
            for s, e in zip(starts, ends)]


def extract_words(segments: list[dict], text_key: str, mode: str,
                  as_points: bool = False, collar: float = 0.0) -> list[dict]:


    words = []
    for seg in sorted(segments, key=lambda s: (s["start_time"], s["end_time"])):
        toks = tokenize(seg.get(text_key, ""), mode)
        if not toks:
            continue
        intervals = _char_based_intervals(
            (seg["start_time"], seg["end_time"]), toks)
        for tok, (a, b) in zip(toks, intervals):
            if as_points:
                p = (a + b) / 2.0
                a, b = p - collar, p + collar
            words.append({"spk": seg.get("speaker_id", ""),
                          "token": tok, "start": a, "end": b})
    return words


def _edit_counts(ref: list, hyp: list, ref_int=None, hyp_int=None) -> dict:
    """Keep one traceback byte per cell and compute costs one row at a time."""
    n, m = len(ref), len(hyp)
    if not n or not m:
        return {"errors": n + m, "length": n, "ins": m, "del": n, "sub": 0, "cor": 0}

    diagonal, deletion, insertion = 0, 1, 2
    trace = np.empty((n, m), dtype=np.uint8)
    hyp_arr = np.asarray(hyp, dtype=object)
    if ref_int is not None:
        starts = np.asarray([start for start, _ in hyp_int])
        ends = np.asarray([end for _, end in hyp_int])

    j_idx = np.arange(m + 1, dtype=np.int32)
    prev = j_idx
    for i, token in enumerate(ref):
        diag = prev[:-1] + (hyp_arr != token)
        if ref_int is not None:
            start, end = ref_int[i]
            diag[~((start < ends) & (end > starts))] = _INF
        up = prev[1:] + 1
        row = np.empty_like(prev)
        row[0] = i + 1
        row[1:] = np.minimum(diag, up)
        row -= j_idx
        np.minimum.accumulate(row, out=row)
        row += j_idx

        # Preserve the traceback priority on ties: diagonal, deletion, insertion.
        trace[i] = np.where(row[1:] == diag, diagonal,
                            np.where(row[1:] == up, deletion, insertion))
        prev = row

    i, j = n, m
    ins = dele = sub = cor = 0
    while i and j:
        direction = int(trace[i - 1, j - 1])
        if direction == diagonal:
            if ref[i - 1] == hyp[j - 1]:
                cor += 1
            else:
                sub += 1
            i -= 1
            j -= 1
        elif direction == deletion:
            dele += 1
            i -= 1
        else:
            ins += 1
            j -= 1
    dele += i
    ins += j
    return {"errors": ins + dele + sub, "length": n,
            "ins": ins, "del": dele, "sub": sub, "cor": cor}


def levenshtein(ref: list, hyp: list) -> dict:
    """Count edits without time constraints."""
    return _edit_counts(ref, hyp)


def tc_levenshtein(ref: list, hyp: list,
                   ref_int: list, hyp_int: list) -> dict:
    """Only allow matches and substitutions on overlapping token intervals."""
    return _edit_counts(ref, hyp, ref_int, hyp_int)


def _min_permutation(ref_by_spk: dict, hyp_by_spk: dict, dist_fn) -> dict:


    r_keys = list(ref_by_spk.keys())
    h_keys = list(hyp_by_spk.keys())
    empty = ([], [])
    size = max(len(r_keys), len(h_keys))
    total = {"errors": 0, "length": 0, "ins": 0, "del": 0, "sub": 0,
             "missed_spk": max(0, len(r_keys) - len(h_keys)),
             "falarm_spk": max(0, len(h_keys) - len(r_keys)),
             "scored_spk": len(r_keys)}
    if size == 0:
        return total
    R = [ref_by_spk[k] for k in r_keys] + [empty] * (size - len(r_keys))
    H = [hyp_by_spk[k] for k in h_keys] + [empty] * (size - len(h_keys))
    dcache = {}
    cost = np.zeros((size, size), dtype=np.int64)
    for a in range(size):
        for b in range(size):
            d = dist_fn(R[a], H[b])
            dcache[(a, b)] = d
            cost[a, b] = d["errors"]
    ri, ci = linear_sum_assignment(cost)
    for a, b in zip(ri, ci):
        d = dcache[(a, b)]
        for k in ("errors", "length", "ins", "del", "sub"):
            total[k] += d[k]
    return total


def score_sample_wer(sample: dict, mode: str, tcp_collar: float) -> dict:

    ref_segs = sample.get("segments_ref", [])
    hyp_segs = sample.get("segments_hyp", [])


    # Interpolate token times; expand hypothesis midpoints for tcpWER.
    ref_words = extract_words(ref_segs, "raw_transcript", mode, as_points=False)
    hyp_words = extract_words(hyp_segs, "text", mode, as_points=False)
    hyp_words_tc = extract_words(hyp_segs, "text", mode,
                                 as_points=True, collar=tcp_collar)


    ref_stream = [w["token"] for w in ref_words]
    hyp_stream = [w["token"] for w in hyp_words]
    wer = levenshtein(ref_stream, hyp_stream)


    def group(words, with_time=False):
        g: dict = {}
        for w in words:
            g.setdefault(w["spk"], ([], []))
            g[w["spk"]][0].append(w["token"])
            if with_time:
                g[w["spk"]][1].append((w["start"], w["end"]))
        return g

    cp = _min_permutation(group(ref_words), group(hyp_words),
                          lambda a, b: levenshtein(a[0], b[0]))


    tcp = _min_permutation(
        group(ref_words, with_time=True), group(hyp_words_tc, with_time=True),
        lambda a, b: tc_levenshtein(a[0], b[0], a[1], b[1]))

    return {"wer": wer, "cpwer": cp, "tcpwer": tcp,
            "ref_words": len(ref_stream), "hyp_words": len(hyp_stream)}


def _rate(errors, length):
    return round(errors / length * 100, 2) if length > 0 else 0.0


def classify_sample(ref_len: int, hyp_len: int, hallu_ratio: float = 2.0,
                    trunc_ratio: float = 0.5) -> str:


    if ref_len <= 0:
        return "no_ref"
    r = hyp_len / ref_len
    if r > hallu_ratio:
        return "hallu"
    if r < trunc_ratio:
        return "trunc"
    return "clean"


def score_wer_all(samples: list[dict], mode: str, tcp_collar: float,
                  hallu_ratio: float = 2.0, trunc_ratio: float = 0.5) -> dict:


    blank = lambda: {k: {"errors": 0, "length": 0, "ins": 0, "del": 0, "sub": 0}
                     for k in ("wer", "cpwer", "tcpwer")}
    # Keep both length-filtered and all-reference corpus scores.
    agg_clean = blank()
    agg_all = blank()
    # Keep one entry per chunk, including repeated or missing display IDs.
    details = []
    cnt = {"hallu": 0, "trunc": 0, "clean": 0, "no_ref": 0}

    for sample in samples:
        m = score_sample_wer(sample, mode, tcp_collar)
        status = classify_sample(m["ref_words"], m["hyp_words"],
                                 hallu_ratio, trunc_ratio)
        cnt[status] += 1
        if status != "no_ref":
            for k in ("wer", "cpwer", "tcpwer"):
                for f in ("errors", "length", "ins", "del", "sub"):
                    agg_all[k][f] += m[k][f]
                    if status == "clean":
                        agg_clean[k][f] += m[k][f]
        details.append({
            "WER": _rate(m["wer"]["errors"], m["wer"]["length"]),
            "cpWER": _rate(m["cpwer"]["errors"], m["cpwer"]["length"]),
            "tcpWER": _rate(m["tcpwer"]["errors"], m["tcpwer"]["length"]),
            "ref_words": m["ref_words"],
            "hyp_words": m["hyp_words"],
            "len_ratio": round(m["hyp_words"] / m["ref_words"], 2) if m["ref_words"] else None,
            "status": status,
        })

    scored = cnt["hallu"] + cnt["trunc"] + cnt["clean"]
    metrics = {"wer_scored_count": scored, "wer_noref_count": cnt["no_ref"]}
    if scored == 0:

        return {"metrics": metrics, "details": details}

    metrics.update({
        "hallu_rate": round(cnt["hallu"] / scored, 4),
        "trunc_rate": round(cnt["trunc"] / scored, 4),
        "hallu_count": cnt["hallu"],
        "trunc_count": cnt["trunc"],
        "clean_count": cnt["clean"],
    })

    for key, prefix in (("wer", "WER"), ("cpwer", "cpWER"), ("tcpwer", "tcpWER")):
        a = agg_clean[key]
        metrics[prefix] = _rate(a["errors"], a["length"])
        metrics[f"{prefix}_ins"] = _rate(a["ins"], a["length"])
        metrics[f"{prefix}_del"] = _rate(a["del"], a["length"])
        metrics[f"{prefix}_sub"] = _rate(a["sub"], a["length"])

    for key, prefix in (("wer", "WER"), ("cpwer", "cpWER"), ("tcpwer", "tcpWER")):
        a = agg_all[key]
        metrics[f"{prefix}_all"] = _rate(a["errors"], a["length"])
    return {"metrics": metrics, "details": details}


def offset_segments(segments: list[dict], offset: float) -> list[dict]:
    result = []
    for seg in segments:
        onset = round(seg["start_time"] - offset, 4)
        dur = round(seg["end_time"] - seg["start_time"], 4)
        result.append({**seg, "start_time": onset, "end_time": onset + dur})
    return result


def score_sample(sample: dict, frame_rate: float = DEFAULT_FRAME_RATE,
                 collar: float = 0.0, *, jer_details: bool = False) -> dict:
    chunk_range = sample.get("chunk_range")
    if chunk_range:
        time_offset = chunk_range[0]
        chunk_dur = chunk_range[1] - chunk_range[0]
    else:
        time_offset = 0.0
        chunk_dur = 0.0

    ref_segs = offset_segments(sample.get("segments_ref", []), time_offset)
    hyp_segs = offset_segments(sample.get("segments_hyp", []), time_offset)

    if chunk_dur > 0:
        clipped = []
        for seg in hyp_segs:
            s = max(seg["start_time"], 0.0)
            e = min(seg["end_time"], chunk_dur)
            if s < e:
                clipped.append({**seg, "start_time": s, "end_time": e})
        hyp_segs = clipped

    all_segs = ref_segs + hyp_segs
    max_end = max((s["end_time"] for s in all_segs), default=0.0)
    duration = max(chunk_dur, max_end)

    ref_matrix, sys_matrix, counts, ids = _activity_runs(ref_segs, hyp_segs, duration, frame_rate)

    return {
        "der": compute_der_microseg(ref_segs, hyp_segs, duration, collar=collar),
        "jer": compute_jer(ref_matrix, sys_matrix, counts, speaker_ids=ids if jer_details else None),
        "n_ref_spk": ref_matrix.shape[1],
        "n_hyp_spk": sys_matrix.shape[1],
        "duration": duration,
    }


def score_all(samples: list[dict], collar: float, frame_rate: float, *, jer_details: bool = False) -> dict:
    ders = []
    jers = []
    all_spk_jers = []
    total_scored = total_miss = total_fa = total_spk_err = 0.0
    details = []

    for sample in samples:
        m = score_sample(sample, frame_rate, collar, jer_details=jer_details)
        ders.append(m["der"]["der"])
        jers.append(m["jer"]["jer"])
        all_spk_jers.extend(m["jer"].get("per_spk_jer", []))

        total_scored += m["der"]["scored_s"]
        total_miss += m["der"]["miss_s"]
        total_fa += m["der"]["fa_s"]
        total_spk_err += m["der"]["spk_err_s"]

        details.append({
            "id": sample.get("id", ""),
            "duration": round(m["duration"], 3),
            "n_ref_spk": m["n_ref_spk"],
            "n_hyp_spk": m["n_hyp_spk"],
            "DER": m["der"]["der"],
            "DER_miss": m["der"]["miss"],
            "DER_fa": m["der"]["fa"],
            "DER_spk_err": m["der"]["spk_err"],
            "JER": m["jer"]["jer"],
        })
        if jer_details:
            details[-1]["JER_speakers"] = m["jer"].get("speakers", [])

    n = len(samples)
    if n == 0:
        return {"metrics": {}, "eval_details": []}

    global_jer = float(np.mean(all_spk_jers)) if all_spk_jers else 0.0

    count_correct = sum(1 for d in details if d["n_ref_spk"] == d["n_hyp_spk"])
    count_mae = sum(abs(d["n_ref_spk"] - d["n_hyp_spk"]) for d in details) / n

    metrics = {
        "DER": _der_percent(total_miss + total_fa + total_spk_err, total_scored),
        "DER_miss": _der_percent(total_miss, total_scored),
        "DER_fa": _der_percent(total_fa, total_scored),
        "DER_spk_err": _der_percent(total_spk_err, total_scored),
        "DER_sample_avg": round(float(np.mean(ders)), 2),
        "DER_sample_median": round(float(np.median(ders)), 2),
        "JER": round(global_jer, 2),
        "JER_sample_avg": round(float(np.mean(jers)), 2),
        "JER_sample_median": round(float(np.median(jers)), 2),
        "spk_count_accuracy": round(count_correct / n, 4),
        "spk_count_mae": round(count_mae, 2),
    }

    return {"metrics": metrics, "eval_details": details}


def convert_v2_payload(payload: dict[str, Any]) -> dict[str, Any]:

    converted = dict(payload)
    raw_results = payload.get("results")
    if not isinstance(raw_results, dict):
        return converted


    if isinstance(raw_results.get("collars"), dict):
        converted["result_schema_version"] = 3
        return converted

    legacy_collars = {
        str(key): value
        for key, value in raw_results.items()
        if str(key).startswith("collar=") and isinstance(value, dict)
    }
    if not legacy_collars:
        return converted

    preferred = legacy_collars.get("collar=0.25")
    if preferred is None:
        preferred = legacy_collars[next(iter(legacy_collars))]

    preferred_metrics = preferred.get("metrics", {})
    if not isinstance(preferred_metrics, dict):
        preferred_metrics = {}
    shared_metrics = {
        key: value
        for key, value in preferred_metrics.items()
        if not str(key).startswith("DER")
    }

    preferred_details = preferred.get("eval_details", [])
    if not isinstance(preferred_details, list):
        preferred_details = []
    shared_details = [
        {
            key: value
            for key, value in detail.items()
            if not str(key).startswith("DER")
        }
        for detail in preferred_details
        if isinstance(detail, dict)
    ]

    preferred_params = preferred.get("eval_params", {})
    if not isinstance(preferred_params, dict):
        preferred_params = {}
    shared_params = {
        key: value
        for key, value in preferred_params.items()
        if key != "collar"
    }

    collars: dict[str, dict[str, Any]] = {}
    for collar_key, result in legacy_collars.items():
        metrics = result.get("metrics", {})
        details = result.get("eval_details", [])
        params = result.get("eval_params", {})
        if not isinstance(metrics, dict):
            metrics = {}
        if not isinstance(details, list):
            details = []
        if not isinstance(params, dict):
            params = {}
        collars[collar_key] = {
            "metrics": {
                key: value
                for key, value in metrics.items()
                if str(key).startswith("DER")
            },
            "eval_details": [
                {
                    key: value
                    for key, value in detail.items()
                    if key == "id" or str(key).startswith("DER")
                }
                for detail in details
                if isinstance(detail, dict)
            ],
            "eval_params": {
                "collar": params.get(
                    "collar", float(collar_key.removeprefix("collar="))
                ),
            },
        }

    converted["result_schema_version"] = 3
    converted["results"] = {
        "metrics": shared_metrics,
        "eval_details": shared_details,
        "eval_params": shared_params,
        "collars": collars,
    }
    return converted


def _nonnegative_float(value: str) -> float:
    number = float(value)
    if not np.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("expected a finite nonnegative number")
    return number


def main():
    parser = argparse.ArgumentParser(
        description="SDR scoring: DER/JER and WER/cpWER/tcpWER")
    parser.add_argument("--input", required=True,
                        help="Inference JSONL containing model_infer_result")
    parser.add_argument("--collar", type=_nonnegative_float, nargs="+", default=[0.0],
                        help="DER collars in seconds (default: 0.0)")
    parser.add_argument("--tcp-collar", type=_nonnegative_float, default=5.0,
                        help="tcpWER time collar in seconds (default: 5.0)")
    parser.add_argument("--tokenize", choices=["mixed", "char"], default="mixed",
                        help="Tokenization: mixed=CJK characters and other words; char=characters")
    parser.add_argument("--hallu-ratio", type=_nonnegative_float, default=2.0,
                        help="Upper hypothesis/reference token ratio (default: 2.0)")
    parser.add_argument("--trunc-ratio", type=_nonnegative_float, default=0.5,
                        help="Lower hypothesis/reference token ratio (default: 0.5)")
    parser.add_argument("--jer-details", action="store_true",
                        help="Include speaker matches, frame counts and per-speaker JER in eval_details")
    parser.add_argument("--resolution", type=float, default=10.0,
                        help="JER frame resolution in milliseconds (default: 10)")
    parser.add_argument("--model-path", default="",
                        help="Model path for output metadata")

    args = parser.parse_args()
    if args.trunc_ratio > args.hallu_ratio:
        parser.error("--trunc-ratio must not exceed --hallu-ratio")
    if not np.isfinite(args.resolution) or args.resolution <= 0:
        parser.error("--resolution must be a finite positive number of milliseconds")
    # Keep fractional frame rates, e.g. 30 ms corresponds to 33 1/3 Hz.
    frame_rate = 1000.0 / args.resolution
    if not np.isfinite(frame_rate):
        parser.error("--resolution is too small to represent the frame rate")

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"[ERROR] Input file not found: {input_path}", file=sys.stderr)
        sys.exit(1)

    output_dir = input_path.parent
    base_name = input_path.stem
    resolved_jsonl_path = output_dir / f"{base_name}_resolved.jsonl"
    resolved_json_path = output_dir / f"{base_name}_resolved.json"


    entries = []
    with open(input_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                entries.append(json.loads(line))

    if not entries:
        print(f"[ERROR] Input file is empty: {input_path}", file=sys.stderr)
        sys.exit(1)


    parse_fail_count = 0
    for entry in entries:
        chunk_range = entry.get("chunk_range", [0.0, 0.0])
        time_offset = chunk_range[0] if chunk_range else 0.0
        model_result = entry.get("model_infer_result", "")
        segments_hyp = parse_sdr_output(model_result, time_offset)
        entry["segments_hyp"] = segments_hyp
        if not segments_hyp and model_result.strip():
            parse_fail_count += 1


    with open(resolved_jsonl_path, "w", encoding="utf-8") as f:
        for entry in entries:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    print(f"[INFO] Resolved JSONL: {resolved_jsonl_path}")
    print(f"  Samples: {len(entries)}")
    hyp_counts = [len(e["segments_hyp"]) for e in entries]
    print(f"  segments_hyp: min={min(hyp_counts)}, max={max(hyp_counts)}, "
          f"avg={sum(hyp_counts)/len(hyp_counts):.1f}")
    if parse_fail_count:
        print(f"  [WARN] {parse_fail_count} non-empty predictions yielded no valid segments")


    print(f"\n[INFO] Computing WER/cpWER/tcpWER (tokenize={args.tokenize}, "
          f"tcp_collar={args.tcp_collar}, hallu_ratio={args.hallu_ratio}, "
          f"trunc_ratio={args.trunc_ratio}) ...")
    wer_all = score_wer_all(entries, args.tokenize, args.tcp_collar,
                            hallu_ratio=args.hallu_ratio,
                            trunc_ratio=args.trunc_ratio)
    wm = wer_all["metrics"]
    if "WER" not in wm:
        print(f"  [N/A] No reference transcripts (no_ref={wm['wer_noref_count']}/"
              f"{len(entries)}); skipping WER/cpWER/tcpWER")
    else:
        print(f"  hallu_rate={wm['hallu_rate']:.4f} ({wm['hallu_count']} overlong) "
              f"trunc_rate={wm['trunc_rate']:.4f} ({wm['trunc_count']} underlong) "
              f"clean={wm['clean_count']}/{wm['wer_scored_count']} "
              f"(no_ref={wm['wer_noref_count']})")
        print(f"  [clean] WER={wm['WER']:.2f}%  cpWER={wm['cpWER']:.2f}%  "
              f"tcpWER={wm['tcpWER']:.2f}%")
        print(f"  [all]   WER={wm['WER_all']:.2f}%  cpWER={wm['cpWER_all']:.2f}%  "
              f"tcpWER={wm['tcpWER_all']:.2f}%")


    results = {}

    for collar in args.collar:
        collar_key = f"collar={collar}"
        print(f"\n[INFO] Scoring {collar_key} ...")

        result = score_all(entries, collar, frame_rate, jer_details=args.jer_details)

        result["metrics"].update(wm)
        for d, wd in zip(result["eval_details"], wer_all["details"], strict=True):
            d.update({"WER": wd["WER"], "cpWER": wd["cpWER"],
                      "tcpWER": wd["tcpWER"], "len_ratio": wd["len_ratio"],
                      "status": wd["status"]})
        result["eval_params"] = {
            "collar": collar,
            "frame_resolution_ms": args.resolution,
            "tcp_collar": args.tcp_collar,
            "tokenize": args.tokenize,
            "hallu_ratio": args.hallu_ratio,
            "trunc_ratio": args.trunc_ratio,
        }
        results[collar_key] = result

        m = result["metrics"]
        print(f"  DER={m['DER']:.2f}% (miss={m['DER_miss']:.2f}%, "
              f"fa={m['DER_fa']:.2f}%, spk_err={m['DER_spk_err']:.2f}%)")
        print(f"  DER_sample_avg={m['DER_sample_avg']:.2f}%")
        print(f"  JER={m['JER']:.2f}%")
        if "WER" in m:
            print(f"  hallu_rate={m['hallu_rate']:.4f} trunc_rate={m['trunc_rate']:.4f}  "
                  f"[clean] WER={m['WER']:.2f}%  cpWER={m['cpWER']:.2f}%  "
                  f"tcpWER={m['tcpWER']:.2f}%")
        else:
            print("  WER/cpWER/tcpWER: N/A (no reference transcripts)")
        print(f"  spk_count_accuracy={m['spk_count_accuracy']:.4f}, "
              f"mae={m['spk_count_mae']:.2f}")


    eval_set_name = base_name
    if eval_set_name.endswith("_result"):
        eval_set_name = eval_set_name[:-len("_result")]

    output = {
        "eval_set": eval_set_name,
        "task_type": "sdr",
        "model_path": args.model_path or "",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "sample_count": len(entries),
        "resolved_jsonl": resolved_jsonl_path.name,
        "results": results,
    }

    # Store shared metrics once and DER separately for each collar.
    output = convert_v2_payload(output)

    with open(resolved_json_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(f"\n[DONE] Scores: {resolved_json_path}")


if __name__ == "__main__":
    main()

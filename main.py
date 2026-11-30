"""Classify a vibration series and estimate when its baseline changed.

Reads every case in MAKEFUN_INPUT_DIR (default /input): a UTF-8 JSON
line {"timestamps": [...], "values": [...]}. Writes one answer per
case to MAKEFUN_OUTPUT_DIR (default /output):
{"label": <one of five>, "onset_time": <number or null>}.

Method, in log10 space throughout (amplitudes are positive and the
noise is multiplicative):
  1. Split off inactive floor readings at the largest gap in the
     sorted log values, when that gap is wide and the low cluster is
     not the bulk of the series.
  2. Mark isolated glitches (a reading that jumps away from both
     neighbours and straight back); they still count as active
     readings for the count and span rules.
  3. Apply the insufficient-data rules (too few active readings, too
     short an active span, or an unconfirmable tail departure).
  4. Look for a spike: a run of readings above the series envelope
     (the upper quartile of window medians) that later falls back
     into the envelope and stays there.
  5. Otherwise scan split points for the strongest upward level
     contrast. A post segment that keeps rising is a sustained rise;
     one that levels off is a step. The onset is placed where the
     series first departs for good (midpoint level crossing for a
     step, baseline departure for a rise) and read as the midpoint
     between the bracketing active readings.
"""

import json
import math
import os
from statistics import median

FLOOR_GAP = 0.45        # dex; a wider sorted-log gap marks floor readings
GLITCH_JUMP = 0.5       # dex away from both neighbours, and straight back
CHANGE_MIN = 0.065      # dex; smallest level contrast worth calling a change
ENVELOPE = 0.04         # dex above the early 90th percentile: a rise has begun


def quantile(sorted_vals, p):
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    x = p * (len(sorted_vals) - 1)
    lo = int(math.floor(x))
    hi = min(lo + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (x - lo)


def split_floor(t, v):
    """Drop inactive floor readings: the cluster below the widest gap
    in sorted log values, when the gap is wide and not the bulk."""
    n = len(v)
    logs = sorted(math.log10(x) for x in v)
    best_gap, best_j = 0.0, -1
    for j in range(n - 1):
        gap = logs[j + 1] - logs[j]
        if gap > best_gap:
            best_gap, best_j = gap, j
    if best_gap >= FLOOR_GAP and 0 <= best_j and best_j + 1 <= 0.6 * n:
        thr = 10 ** ((logs[best_j] + logs[best_j + 1]) / 2)
        kept = [(tt, vv) for tt, vv in zip(t, v) if vv > thr]
        if kept:
            return kept
    return list(zip(t, v))


def mark_glitches(y):
    """Indices of isolated one-reading excursions: far from both
    neighbours, which agree with each other. A level switch or a
    regime change never has that out-and-back shape."""
    bad = set()
    for i in range(1, len(y) - 1):
        if (abs(y[i] - y[i - 1]) > GLITCH_JUMP
                and abs(y[i] - y[i + 1]) > GLITCH_JUMP
                and abs(y[i - 1] - y[i + 1]) < 0.25):
            bad.add(i)
    return bad


def window_medians(y, w=5):
    return [median(y[s:s + w]) for s in range(len(y) - w + 1)]


def first_crossing(y, threshold, start, stop):
    """First index in [start, stop) whose forward windows (5 and 10
    readings) both sit above the threshold: a departure that lasts,
    not a transient that decays back."""
    for i in range(start, min(stop, len(y))):
        window = y[i:i + 5]
        if len(window) < 2:
            break
        if median(window) > threshold and median(y[i:i + 10]) > threshold:
            return i
    return None


def confirmed(ct, onset_i):
    """The brief's gates for a confirmed change at onset_i."""
    pre, post = ct[:onset_i], ct[onset_i:]
    return (len(pre) >= 6 and pre[-1] - pre[0] >= 10
            and len(post) >= 7 and post[-1] - post[0] >= 14)


def find_spike(ct, cy):
    """A run of readings above the series envelope that returns into
    the envelope for good. Returns the onset index or None."""
    n = len(cy)
    if n < 20:
        return None
    env = quantile(sorted(window_medians(cy)), 0.75) + 0.03
    run_start = None
    for i, y in enumerate(cy):
        if y > env:
            if run_start is None:
                run_start = i
        else:
            if run_start is not None and i - run_start >= 3:
                run = cy[run_start:i]
                rest = cy[i:]
                if (median(run) >= env + 0.08 and len(rest) >= 5
                        and median(rest) <= env + 0.05
                        and confirmed(ct, run_start)):
                    return run_start
            run_start = None
    return None


def tail_check(ta, cy, ct):
    """Rule C: a clear upward departure only at the very end, with 2
    to 5 elevated readings after glitches are excluded, which is not
    a return to an earlier high regime, and whose tail span test on
    the full active timestamps comes out under 7 days."""
    n = len(cy)
    if n < 8:
        return "no_change", None
    base = median(cy[: max(6, n - 5)])
    suffix = 0
    for i in range(n - 1, -1, -1):
        if cy[i] > base + CHANGE_MIN:
            suffix += 1
        else:
            break
    if suffix < 2 or suffix > 5:
        return "no_change", None
    pre = cy[:n - suffix]
    if pre and max(pre) >= cy[-1] - 0.03:
        return "no_change", None  # a return to an earlier high regime
    first_tail_time = ct[n - suffix]
    pre_last_time = ct[n - suffix - 1]
    if ta[-1] - (pre_last_time + first_tail_time) / 2 < 7:
        return "insufficient_data", None
    return "no_change", None


def classify(t, v):
    if len(t) == 0:
        return "insufficient_data", None
    active = split_floor(t, v)
    ta = [a for a, _ in active]
    ya = [math.log10(b) for _, b in active]
    na = len(ya)

    # Rules A and B use every active reading, glitches included.
    if na < 15 or (ta[-1] - ta[0]) < 14:
        return "insufficient_data", None

    glitches = mark_glitches(ya)
    ct = [ta[i] for i in range(na) if i not in glitches]
    cy = [ya[i] for i in range(na) if i not in glitches]
    n = len(cy)
    if n < 13:
        return "insufficient_data", None

    spike_i = find_spike(ct, cy)
    if spike_i is not None:
        return "spike_recovery", (ct[spike_i - 1] + ct[spike_i]) / 2

    # Candidate change: the confirmable split with the strongest
    # upward level contrast (at least 6 readings before, 7 after).
    # On very long series the scan runs on a decimated copy (the
    # contrast is a level difference; decimation preserves it) and
    # the split is mapped back to full resolution.
    if n > 4000:
        sub = (n + 3999) // 4000
        sy = cy[::sub]
    else:
        sub, sy = 1, cy
    m = len(sy)
    stride = max(1, m // 200)
    best_s, best_score = None, 0.0
    for k in range(6, m - 6, stride):
        score = median(sy[k:]) - median(sy[:k])
        if score > best_score:
            best_s, best_score = k, score
    if best_s is None or best_score < CHANGE_MIN:
        return tail_check(ta, cy, ct)
    best_k = min(max(best_s * sub, 6), n - 7)

    # Provisional onset: the midpoint level between the two segments
    # of the best split, crossed for good near that split.
    level = (median(cy[:best_k]) + median(cy[best_k:])) / 2
    prov = first_crossing(cy, level, max(2, best_k - n // 2), n)
    if prov is None:
        prov = best_k

    # Shape, judged on the segment after the provisional onset: a
    # step is flat from there, a rise keeps climbing.
    post = cy[prov:]
    half = max(3, len(post) // 2)
    third = max(3, len(post) // 3)
    is_rise = (median(post[-half:]) - median(post[:half]) > 0.06
               or median(post[-third:]) - median(post[third:2 * third]) > 0.05)

    if is_rise:
        # A rise starts where the series first rises above the
        # envelope of its early segment (its 90th percentile) and
        # stays above it.
        early = sorted(cy[: max(10, best_k // 2)])
        threshold = quantile(early, 0.9) + ENVELOPE
        onset_i = first_crossing(cy, threshold, 2, n)
        if onset_i is None:
            onset_i = prov
        label = "sustained_rise"
    else:
        onset_i = prov
        label = "step_stable"
    if not confirmed(ct, onset_i):
        return tail_check(ta, cy, ct)
    return label, (ct[onset_i - 1] + ct[onset_i]) / 2


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(in_dir, name), encoding="utf-8") as fh:
            case = json.loads(fh.readline())
        label, onset = classify(case["timestamps"], case["values"])
        answer = {"label": label, "onset_time": onset}
        out_path = os.path.join(out_dir, name[:-3] + ".out")
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(answer) + "\n")


if __name__ == "__main__":
    main()

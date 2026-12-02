import json
import math
import os
import statistics


def med(xs):
    return statistics.median(xs)


def active_readings(ts, vs):
    logs = [math.log10(v) for v in vs]
    srt = sorted(logs)
    gap = 0.0
    cut = None
    for j in range(1, len(srt)):
        g = srt[j] - srt[j - 1]
        if g > gap:
            gap = g
            cut = 0.5 * (srt[j] + srt[j - 1])
    if gap > 0.5:
        out = [(ts[i], logs[i]) for i in range(len(ts)) if logs[i] >= cut]
    else:
        out = list(zip(ts, logs))
    return out


def drop_glitches(act):
    n = len(act)
    bad = [False] * n
    for i in range(n):
        before = [act[j][1] for j in range(max(0, i - 3), i)]
        after = [act[j][1] for j in range(i + 1, min(n, i + 4))]
        if len(before) < 2 or len(after) < 2:
            continue
        mb = med(before)
        ma = med(after)
        if abs(mb - ma) > 0.25:
            continue
        if abs(act[i][1] - mb) > 0.5 and abs(act[i][1] - ma) > 0.5:
            bad[i] = True
    for i in range(n - 1):
        if bad[i] or bad[i + 1]:
            continue
        before = [act[j][1] for j in range(max(0, i - 3), i)]
        after = [act[j][1] for j in range(i + 2, min(n, i + 5))]
        if len(before) < 2 or len(after) < 2:
            continue
        mb = med(before)
        ma = med(after)
        if abs(mb - ma) > 0.25:
            continue
        if abs(act[i][1] - mb) > 0.5 and abs(act[i][1] - ma) > 0.5 and \
           abs(act[i + 1][1] - mb) > 0.5 and abs(act[i + 1][1] - ma) > 0.5:
            bad[i] = True
            bad[i + 1] = True
    return [act[i] for i in range(n) if not bad[i]]


def make_bins(act, nb):
    t0 = act[0][0]
    t1 = act[-1][0]
    span = t1 - t0
    if span <= 0:
        return [(t0, med([y for _, y in act]), len(act))]
    nb = max(6, min(nb, len(act) // 2))
    out = []
    for b in range(nb):
        lo = t0 + span * b / nb
        hi = t0 + span * (b + 1) / nb
        w = [y for tt, y in act if lo <= tt < hi or (b == nb - 1 and tt == hi)]
        if w:
            out.append((0.5 * (lo + hi), med(w), len(w)))
    return out


def line_fit(xs, ys):
    n = len(xs)
    if n == 0:
        return 0.0, 0.0, 0.0
    if n == 1:
        return ys[0], 0.0, 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    sl = 0.0
    if den > 1e-12:
        sl = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
    ic = my - sl * mx
    err = sum((y - (ic + sl * x)) ** 2 for x, y in zip(xs, ys))
    return ic, sl, err


def classify(ts, vs):
    act = active_readings(ts, vs)
    if len(act) < 15 or act[-1][0] - act[0][0] < 14.0:
        return "insufficient_data", None
    kept = drop_glitches(act)
    if len(kept) < 10:
        return "no_change", None
    kt = [p[0] for p in kept]
    kv = [p[1] for p in kept]
    n = len(kept)
    roll = []
    for i in range(n):
        w = kv[max(0, i - 1): min(n, i + 2)]
        roll.append(med(w))
    pk = max(range(n), key=lambda i: roll[i])
    if 6 <= pk < n - 7:
        pre_vals = [kv[j] for j in range(pk) if kt[pk] - kt[j] <= 21.0]
        post_vals = kv[pk + 1:]
        if len(pre_vals) >= 6 and len(post_vals) >= 7:
            srt = sorted(pre_vals)
            pre_hi = srt[int(0.75 * (len(srt) - 1))]
            post_hi = sorted(post_vals)[int(0.75 * (len(post_vals) - 1))]
            if roll[pk] - pre_hi >= 0.20 and post_hi - pre_hi < 0.35:
                hi = [j for j in range(n) if kv[j] > pre_hi + 0.15]
                hi = [j for j in hi if kt[j] <= kt[pk] + 3.0]
                if len(hi) >= 3 and kt[hi[-1]] - kt[hi[0]] >= 2.0:
                    on = None
                    for j in range(1, n):
                        if roll[j] > pre_hi + 0.15 and roll[j - 1] <= pre_hi + 0.15:
                            on = 0.5 * (kt[j - 1] + kt[j])
                            break
                    if on is None:
                        on = kt[pk]
                    on = max(ts[0], min(ts[-1], on))
                    oi = 0
                    while oi < n and kt[oi] < on:
                        oi += 1
                    if oi >= 6 and kt[oi - 1] - kt[0] >= 10.0 and n - oi >= 7 and kt[-1] - kt[oi] >= 14.0:
                        return "spike_recovery", on
    nb = 24
    bins = make_bins(kept, nb)
    if len(bins) < 8:
        return "no_change", None
    xs = [b[0] for b in bins]
    ys = [b[1] for b in bins]
    base = med(ys[:4])
    early = ys[: max(4, len(ys) // 2)]
    diffs = [abs(early[i] - early[i - 1]) for i in range(1, len(early))]
    noise = med(diffs) * 1.48 if diffs else 0.05
    noise = max(0.01, min(noise, 0.12))
    _, _, err0 = line_fit(xs, ys)
    best = None
    for s in range(4, len(bins) - 3):
        _, _, e1 = line_fit(xs[:s], ys[:s])
        _, _, e2 = line_fit(xs[s:], ys[s:])
        tot = e1 + e2
        if best is None or tot < best[0]:
            best = (tot, s)
    if best is None:
        return "no_change", None
    tot, split = best
    post_med = med(ys[split:])
    pre_med = med(ys[:split])
    elev = post_med - pre_med
    margin = max(0.06, 2.0 * noise)
    if err0 - tot < 0.02 or elev < margin:
        return "no_change", None
    _, post_slope, _ = line_fit(xs[split:], ys[split:])
    post_level = med(ys[split:])
    post_span = xs[-1] - xs[split]
    rising = post_slope * post_span > 0.25
    onset = None
    kt = [p[0] for p in kept]
    kv = [p[1] for p in kept]
    if rising:
        thresh = base + max(0.10, 1.5 * noise)
        for i in range(6, len(kept)):
            if kt[i - 1] - kt[0] < 10.0:
                continue
            if kv[i] > thresh and kv[i - 1] <= thresh:
                nxt = kv[i: i + 3]
                if len(nxt) >= 2 and sum(1 for z in nxt if z > thresh) >= 2:
                    onset = 0.5 * (kt[i - 1] + kt[i])
                    break
    else:
        pre_level = pre_med
        mid = 0.5 * (pre_level + post_level)
        for i in range(6, len(kept)):
            if kt[i - 1] - kt[0] < 10.0:
                continue
            if kv[i] > mid and kv[i - 1] <= mid:
                nxt = kv[i: i + 5]
                prv = kv[max(0, i - 5): i]
                if len(nxt) >= 3 and len(prv) >= 3:
                    if abs(med(nxt) - post_level) <= 0.02 and abs(med(prv) - pre_level) <= 0.05:
                        onset = 0.5 * (kt[i - 1] + kt[i])
                        break
    if onset is None:
        onset = xs[split]
    onset = max(ts[0], min(ts[-1], onset))
    oi = 0
    while oi < len(kept) and kept[oi][0] < onset:
        oi += 1
    pre_n = oi
    post_n = len(kept) - oi
    if pre_n < 6 or post_n < 7:
        return "no_change", None
    if kept[oi - 1][0] - kept[0][0] < 10.0:
        return "no_change", None
    if kept[-1][0] - kept[oi][0] < 14.0:
        tail = kv[oi:]
        if 2 <= len(tail) <= 5:
            mid = 0.5 * (kept[oi - 1][0] + kept[oi][0])
            if act[-1][0] - mid < 7.0:
                return "insufficient_data", None
        return "no_change", None
    pre_level = med(kv[:oi])
    post = kv[oi:]
    third = max(2, len(post) // 3)
    early_post = med(post[:third])
    late_post = med(post[-third:])
    peak = max(ys[split:])
    if late_post - pre_level < 0.35 and peak - pre_level >= 0.25:
        hi = [j for j in range(oi, len(kept)) if kv[j] > pre_level + 0.25]
        if len(hi) >= 3 and kept[hi[-1]][0] - kept[hi[0]][0] >= 2.0:
            return "spike_recovery", onset
    if late_post - early_post > 0.25:
        return "sustained_rise", onset
    return "step_stable", onset


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = sorted(
            e.name for e in os.scandir(in_dir)
            if e.is_file() and e.name.endswith(".in")
        )
    except Exception:
        return
    os.makedirs(out_dir, exist_ok=True)
    for name in names:
        result = {"label": "no_change", "onset_time": None}
        try:
            with open(os.path.join(in_dir, name), "r", encoding="utf-8") as h:
                data = json.loads(h.readline())
            ts = [float(x) for x in data["timestamps"]]
            vs = [float(x) for x in data["values"]]
            label, onset = classify(ts, vs)
            if onset is not None:
                onset = float(onset)
                if not math.isfinite(onset):
                    raise ValueError("bad onset")
                onset = max(ts[0], min(ts[-1], onset))
            result = {"label": label, "onset_time": onset}
        except Exception:
            result = {"label": "no_change", "onset_time": None}
        with open(os.path.join(out_dir, name[:-3] + ".out"), "w", encoding="utf-8") as h:
            h.write(json.dumps(result, allow_nan=False, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()

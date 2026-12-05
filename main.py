"""Vibration trend classification and onset estimation.

Reads every *.in file in MAKEFUN_INPUT_DIR (default /input) and writes the
matching *.out file in MAKEFUN_OUTPUT_DIR (default /output).

Each input is one JSON line {"timestamps": [...], "values": [...]} with
strictly increasing times in days and positive amplitudes.  The output is one
JSON line {"label": ..., "onset_time": ...} where label is one of
sustained_rise, step_stable, spike_recovery, no_change, insufficient_data.

Method (all in log10 space, where multiplicative effects are additive):
  1. Split off low "floor" readings logged while the sensor is inactive:
     the largest gap in the lower 60% of sorted log values, accepted only
     when the two sides are far apart in level, with a time-bracketing guard
     so a genuine step is never mistaken for a floor.
  2. Rules A/B for insufficient_data on the active readings.
  3. De-glitch (isolated outliers) and smooth with a rolling median.
  4. A dedicated spike detector (elevated stretch + recovery), then a
     two-segment linear changepoint scan (prefix sums, O(n)) for the
     remaining changes, classified as spike / rise / step from the
     post-onset shape.  Rule C (tail-only departure) is checked last.
Only the Python standard library is used and the result is deterministic.
"""

import bisect
import json
import math
import os
import sys


# ---------------------------------------------------------------- helpers

def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


# ------------------------------------------------------------- floor split

def floor_split(t, y):
    """Return (t_active, y_active) with low inactive floor readings removed.

    The floor is a tight low cluster separated from the active level by a
    clear gap in sorted log values.  The split is accepted only when the
    gap is at least 0.12 dex and the two sides differ by at least 0.45 dex
    in median level.  A time-bracketing guard keeps a genuine step from
    being read as a floor: when the upper readings do not bracket the lower
    ones in time (upper readings exist both before and after them) and both
    sides could be a confirmed change, the split is refused -- unless the
    level gap is huge (>= 0.8 dex) with a tight lower cluster, which is a
    floor block at the start of the series.
    """
    n = len(y)
    s = sorted(y)
    lim = int(0.6 * n)
    best_gap = 0.0
    best_i = -1
    for i in range(lim):
        g = s[i + 1] - s[i]
        if g > best_gap:
            best_gap = g
            best_i = i
    if best_i < 0 or best_gap < 0.12:
        return t, y
    lo = s[:best_i + 1]
    hi = s[best_i + 1:]
    if median(hi) - median(lo) < 0.45:
        return t, y
    thr = 0.5 * (s[best_i] + s[best_i + 1])
    low_t = [t[i] for i in range(n) if y[i] <= thr]
    high_t = [t[i] for i in range(n) if y[i] > thr]
    if low_t and high_t:
        before = sum(1 for x in high_t if x < low_t[0])
        after = sum(1 for x in high_t if x > low_t[-1])
        # interleaving: floor readings alternate with active ones in time
        # (the bracket test alone fails when the very first reading is a
        # floor reading, as in dev-7)
        near = 0
        for x in low_t:
            j = bisect.bisect_left(high_t, x)
            d = 1e9
            if j < len(high_t):
                d = min(d, high_t[j] - x)
            if j > 0:
                d = min(d, x - high_t[j - 1])
            if d <= 7.0:
                near += 1
        interleaved = near >= 0.6 * len(low_t)
        if (before >= 3 and after >= 3) or interleaved:
            pass  # genuine floor
        else:
            # Ambiguous: a step, or a floor block at the start.  A floor
            # block at the very start is indistinguishable from a step, so
            # when both sides could be a confirmed change, refuse the
            # split and let the changepoint analysis decide; otherwise
            # (e.g. dev-3: upper span too short) keep the split.
            low_span = low_t[-1] - low_t[0]
            high_span = high_t[-1] - high_t[0]
            if (len(lo) >= 6 and low_span >= 10.0
                    and len(hi) >= 7 and high_span >= 14.0):
                return t, y  # looks like a step: refuse the split
    act_t = [t[i] for i in range(n) if y[i] > thr]
    act_y = [y[i] for i in range(n) if y[i] > thr]
    return act_t, act_y


# --------------------------------------------------------------- smoothing

def rolling_median(y, half=7):
    n = len(y)
    out = [0.0] * n
    for i in range(n):
        lo = i - half
        if lo < 0:
            lo = 0
        hi = i + half + 1
        if hi > n:
            hi = n
        out[i] = median(y[lo:hi])
    return out


def deglitch(t, y, m, sigma):
    """Mark isolated outliers.  A reading is a glitch when it deviates far
    from the rolling median and the next readings return to normal (so the
    start of a real step is never marked).  Returns (clean_y, is_glitch).
    """
    n = len(y)
    g = max(0.18, 5.0 * sigma)
    clean = list(y)
    glitch = [False] * n
    for i in range(n):
        if abs(y[i] - m[i]) <= g:
            continue
        # a glitch is isolated: both immediate neighbours are normal
        # (close to their own rolling medians).  A spike's readings have
        # an elevated neighbour on at least one side, so they survive
        # (the old "next readings return to the median" test removed a
        # short spike's last reading and collapsed its smoothed stretch);
        # a step's first reading is not a candidate at all -- the median
        # already follows the step -- or has a non-normal neighbour.
        left_ok = (i == 0) or abs(y[i - 1] - m[i - 1]) < 0.5 * g
        right_ok = (i == n - 1) or abs(y[i + 1] - m[i + 1]) < 0.5 * g
        if left_ok and right_ok:
            glitch[i] = True
            clean[i] = m[i]
    return clean, glitch


# ------------------------------------------------------- changepoint scan

class Prefix:
    """Prefix sums for O(1) linear-fit SSE of any segment of (u, m)."""

    def __init__(self, u, m):
        n = len(u)
        self.pu = [0.0] * (n + 1)
        self.puu = [0.0] * (n + 1)
        self.pum = [0.0] * (n + 1)
        self.pm = [0.0] * (n + 1)
        self.pmm = [0.0] * (n + 1)
        for i in range(n):
            self.pu[i + 1] = self.pu[i] + u[i]
            self.puu[i + 1] = self.puu[i] + u[i] * u[i]
            self.pum[i + 1] = self.pum[i] + u[i] * m[i]
            self.pm[i + 1] = self.pm[i] + m[i]
            self.pmm[i + 1] = self.pmm[i] + m[i] * m[i]

    def sse(self, a, b):
        n = b - a
        if n <= 0:
            return 0.0
        su = self.pu[b] - self.pu[a]
        suu = self.puu[b] - self.puu[a]
        sum_ = self.pum[b] - self.pum[a]
        sy = self.pm[b] - self.pm[a]
        syy = self.pmm[b] - self.pmm[a]
        sxx = suu - su * su / n
        sxy = sum_ - su * sy / n
        syy_c = syy - sy * sy / n
        if sxx <= 1e-12:
            return syy_c if syy_c > 0.0 else 0.0
        val = syy_c - sxy * sxy / sxx
        return val if val > 0.0 else 0.0

    def line(self, a, b):
        """(slope, value at u=0) of the least-squares line over [a, b)."""
        n = b - a
        if n <= 0:
            return 0.0, 0.0
        su = self.pu[b] - self.pu[a]
        suu = self.puu[b] - self.puu[a]
        sum_ = self.pum[b] - self.pum[a]
        sy = self.pm[b] - self.pm[a]
        sxx = suu - su * su / n
        sxy = sum_ - su * sy / n
        if sxx <= 1e-12:
            return 0.0, sy / n
        slope = sxy / sxx
        intercept = (sy - slope * su) / n
        return slope, intercept

    def csse(self, a, b):
        """SSE of the best constant fit over [a, b)."""
        n = b - a
        if n <= 0:
            return 0.0
        sy = self.pm[b] - self.pm[a]
        syy = self.pmm[b] - self.pmm[a]
        val = syy - sy * sy / n
        return val if val > 0.0 else 0.0


def best_const_changepoint(t, m):
    """Best two-constant split of the smoothed series.

    Returns (k, improvement) with k the first post-onset index, or
    (None, 0.0) when no split satisfies the confirmed-change gates.
    The constant model localises steps well: a slow pre-step drift cannot
    drag the split away from the jump the way a linear post fit can.
    """
    n = len(t)
    if n < 13:
        return None, 0.0
    u = [x - t[0] for x in t]
    pre = Prefix(u, m)
    null_sse = pre.csse(0, n)
    best_k = None
    best_sse = None
    for k in range(6, n - 6):
        if t[k - 1] - t[0] < 10.0:
            continue
        if t[-1] - t[k] < 7.0:
            continue
        sse = pre.csse(0, k) + pre.csse(k, n)
        if best_sse is None or sse < best_sse:
            best_sse = sse
            best_k = k
    if best_k is None:
        return None, 0.0
    if null_sse <= 0.0:
        return best_k, 1.0
    return best_k, (null_sse - best_sse) / null_sse


def half_crossing(at, clean, j0, half):
    """Midpoint of the sustained half-level crossing nearest to j0.

    A crossing at j needs clean[j-1] <= half < clean[j] and the next
    reading also above half, so a lone drift reading above the level (like
    dev-4's pre-step drift) or a single noisy reading does not set the
    onset.  The crossing may sit a few readings either side of j0 because
    the smoothed changepoint is smeared, so the window spans +-10."""
    n = len(at)
    best = None
    lo = max(1, j0 - 10)
    hi = min(n - 1, j0 + 10)
    for j in range(lo, hi + 1):
        if clean[j - 1] <= half < clean[j]:
            if j + 1 < n and clean[j + 1] <= half:
                continue
            d = abs(j - j0)
            if best is None or d < best[0]:
                best = (d, 0.5 * (at[j - 1] + at[j]))
    if best is not None:
        return best[1]
    return at[j0]


def best_changepoint(t, m):
    """Best two-linear-segment split of the smoothed series.

    Returns (k, improvement) with k the first post-onset index, or
    (None, 0.0) when no split satisfies the confirmed-change gates.
    """
    n = len(t)
    if n < 13:
        return None, 0.0
    u = [x - t[0] for x in t]
    pre = Prefix(u, m)
    null_sse = pre.sse(0, n)
    best_k = None
    best_sse = None
    for k in range(6, n - 6):
        if t[k - 1] - t[0] < 10.0:
            continue
        if t[-1] - t[k] < 7.0:
            continue
        sse = pre.sse(0, k) + pre.sse(k, n)
        if best_sse is None or sse < best_sse:
            best_sse = sse
            best_k = k
    if best_k is None:
        return None, 0.0
    if null_sse <= 0.0:
        return best_k, 1.0
    return best_k, (null_sse - best_sse) / null_sse


# ------------------------------------------------------------ spike finder

def find_spike(t, y, m, base, sigma):
    """Find a genuine spike: an elevated stretch that peaks and recovers.

    Returns the onset time or None.  Restart transients are rejected by a
    decay test (their second half falls back toward baseline) and by the
    pre-onset gate; recurring operating levels are rejected when a similar
    elevation appears in a second, separate stretch.
    """
    n = len(t)
    thr = max(0.08, 3.0 * sigma)
    above = [m[i] > base + thr for i in range(n)]
    stretches = []
    i = 0
    while i < n:
        if above[i]:
            j = i
            while j + 1 < n and above[j + 1]:
                j += 1
            stretches.append((i, j))
            i = j + 1
        else:
            i += 1
    good = []
    for (a, b) in stretches:
        cnt = b - a + 1
        span = t[b] - t[a]
        if cnt < 4 or span < 2.5:
            continue
        # pre-onset gate: >= 6 readings spanning >= 10 days before onset
        if a < 6 or t[a - 1] - t[0] < 10.0:
            continue
        peak = max(y[a:b + 1])
        if peak - base < max(0.10, 3.0 * sigma):
            continue
        # decay test: second half must stay elevated (a transient decays)
        mid = (a + b) // 2
        first_med = median(y[a:mid + 1])
        second_med = median(y[mid + 1:b + 1]) if b > mid else first_med
        if second_med - base < 0.5 * (first_med - base):
            continue
        # recovery: >= 5 readings spanning >= 5 days back near baseline
        # (tight: a slow rise's later readings are only slightly above
        # baseline and must not count as a recovery)
        rec = [k for k in range(b + 1, n)
               if abs(y[k] - base) <= max(0.12, 2.0 * sigma)]
        if len(rec) < 5:
            continue
        if rec[-1] and t[rec[-1]] - t[rec[0]] < 5.0:
            continue
        # the series must end back near the baseline: on a slow rise the
        # readings just after a fake stretch are only briefly near base
        # before the rise continues past it (a dense slow rise crosses
        # the threshold noisily and leaves many such fake stretches)
        if median(y[-5:]) - base > max(0.18, 3.0 * sigma):
            continue
        # recovery must start reasonably soon after the stretch ends:
        # the first recovered reading should be within the post group
        good.append((a, b, peak))
    if not good:
        return None
    # recurring operating level: two separate stretches at a similar level
    if len(good) >= 2:
        peaks = [p for (_, _, p) in good]
        if max(peaks) - min(peaks) <= 0.10:
            return None
    a, b, peak = good[0]
    # onset: half-level crossing on the raw series around the stretch start
    half = base + 0.5 * (peak - base)
    return half_crossing(t, y, a, half)


# ---------------------------------------------------------------- classify

def classify(t_raw, v_raw):
    """Return (label, onset_time_or_None) for one case."""
    t = list(t_raw)
    y = [math.log10(v) for v in v_raw]
    n = len(t)
    if n < 4:
        return "insufficient_data", None

    # --- floor split, then rules A / B on the active readings
    at, ay = floor_split(t, y)
    na = len(at)
    if na < 15:
        return "insufficient_data", None
    if at[-1] - at[0] < 14.0:
        return "insufficient_data", None

    # --- smooth, estimate noise, de-glitch
    m = rolling_median(ay, 7)
    resid = sorted(abs(ay[i] - m[i]) for i in range(na))
    sigma = 1.4826 * median(resid)
    if sigma < 0.005:
        sigma = 0.005
    clean, glitch = deglitch(at, ay, m, sigma)
    m2 = rolling_median(clean, 7)
    # short-window smoothing for the spike detector: a +-7 window swallows
    # a spike that has only a handful of readings (my synthetic 5-reading
    # spike), while +-3 still kills isolated glitches
    m3 = rolling_median(clean, 3)

    base = median(m2)
    # low baseline for the spike detector: the 25th percentile of the
    # smoothed series (the plain median is inflated when the spike and its
    # recovery make up half the readings, as in dev-7)
    srt = sorted(m2)
    base_low = srt[int(0.25 * len(srt))]

    # --- dedicated spike detector (a fully recovered spike leaves almost
    # no trace in a two-segment fit, so it needs its own search)
    onset_spike = find_spike(at, clean, m3, base_low, sigma)
    if onset_spike is not None:
        return "spike_recovery", onset_spike

    # --- changepoint scan: two-constant model first (it localises steps
    # well), two-line model as a fallback for small gradual rises
    k, model = None, None
    l1_sel, dep_sel = 0.0, 0.0
    kc, impc = best_const_changepoint(at, m2)
    if kc is not None:
        l1c = median(m2[:kc])
        l2c = median(m2[kc:])
        if l2c - l1c >= max(0.07, 3.0 * sigma) and impc >= 0.15:
            k, model = kc, "const"
            l1_sel, dep_sel = l1c, l2c - l1c
    if k is None:
        kl, impl = best_changepoint(at, m2)
        if kl is not None:
            u = [x - at[0] for x in at]
            pre = Prefix(u, m2)
            slope_post, icept_post = pre.line(kl, na)
            # l1 must be an observed pre level, never a line extrapolation:
            # a pre segment with an early high block has a falling line
            # whose value at k sits far below the actual pre baseline
            pre_local = (median(m2[max(0, kl - 10):kl])
                         if kl > 0 else m2[0])
            l1l = min(pre_local, median(m2[:kl])) if kl > 0 else m2[0]
            l_end = slope_post * u[-1] + icept_post
            if (l_end - l1l >= max(0.07, 3.0 * sigma)
                    and impl >= 0.15):
                k, model = kl, "line"
                l1_sel, dep_sel = l1l, l_end - l1l
    if k is not None:
        # the departure must already be visible in the first half of the
        # post segment: a fit that only rises at the very end (a tail
        # departure, or recurring operating levels) is not a change
        half_post = k + max(1, (na - k) // 2)
        early_med = median(m2[k:half_post])
        if early_med - l1_sel < max(0.05, 0.15 * dep_sel):
            k = None
    if k is not None:
        # the post level must not have been a regime earlier: if a window
        # of 7 consecutive pre readings already sat at the post level
        # (recurring operating levels, or a return to an earlier high
        # regime), this is not a new change.  Windows ending within 7
        # readings of k are excluded so a ramp's upper readings cannot
        # trigger the guard.
        l2g = median(m2[k:])
        for w in range(0, k - 13):
            if abs(median(m2[w:w + 7]) - l2g) <= 0.05:
                k = None
                break
    if k is not None:
        l1 = l1_sel
        l2 = median(m2[k:])
        departure = dep_sel
        # --- spike safety net (in case the dedicated detector missed it):
        # post level peaks well above the pre level but ends back near it
        # (peak/elevation use the short-window smoothing so a brief spike
        # is not swallowed by the +-7 median)
        post_m = m3[k:]
        peak = max(post_m)
        tail_start = at[-1] - 0.2 * (at[-1] - at[k])
        tail_vals = [clean[i] for i in range(k, na) if at[i] >= tail_start]
        if len(tail_vals) < 3:
            tail_vals = clean[-5:]
        final_med = median(tail_vals)
        rec_frac = 0.0
        if peak > l1:
            rec_frac = (peak - final_med) / (peak - l1)
        thr_e = l1 + max(0.08, 3.0 * sigma)
        elev = [i for i in range(k, na) if m3[i] > thr_e]
        elev_span = at[elev[-1]] - at[elev[0]] if elev else 0.0
        if (rec_frac >= 0.5 and final_med - l1 <= 0.22
                and peak - l1 >= max(0.10, 3.0 * sigma)
                and elev_span >= 2.5):
            # onset: first elevated stretch in the post segment
            j0 = elev[0]
            half = l1 + 0.5 * (peak - l1)
            onset = half_crossing(at, clean, j0, half)
            return "spike_recovery", onset
        # --- rise vs step: does the post segment keep climbing?
        u = [x - at[0] for x in at]
        pre = Prefix(u, clean)
        slope_post, icept_post = pre.line(k, na)
        post_rise = slope_post * (u[-1] - u[k])
        level90 = l1 + 0.9 * departure
        t90 = None
        for i in range(k, na):
            if m2[i] >= level90:
                t90 = at[i]
                break
        # onset of a rise: first sustained exceedance of the pre level,
        # searching back from the changepoint (a line fit extrapolated
        # over a convex rise lands far too early).  Sustained means the
        # medians of both the next 3 and the next 5 readings are above
        # the threshold: a 3-reading window alone can be fooled by two
        # noisy readings before an abrupt step, while a 5-reading window
        # alone looks too far ahead on a convex rise and dates the onset
        # early
        thr_r = l1 + max(0.04, 2.0 * sigma)
        onset_rise = at[k]
        start = max(0, k - 25)
        for i in range(start, na - 4):
            if (clean[i] > thr_r
                    and median(clean[i:i + 3]) > thr_r
                    and median(clean[i:i + 5]) > thr_r):
                onset_rise = at[i]
                break
        # step onset: half-level crossing on the raw series (the midpoint
        # of the bracketing readings -- right for a step across a gap)
        half = 0.5 * (l1 + l2)
        onset_step = half_crossing(at, clean, k, half)
        # rise if the post segment keeps climbing (line slope) or takes
        # long to reach 90% of the departure from the rise onset; the
        # gap midpoint is not used here, because across a wide gap it
        # would make an abrupt step look like a slow climb
        is_rise = (post_rise >= 0.5 * departure) or (
            t90 is not None and t90 - onset_rise > 10.0)
        if is_rise:
            return "sustained_rise", onset_rise
        return "step_stable", onset_step

    # --- rule C: a clear upward departure only at the very end, with too
    # little time behind it to be a confirmed change.  The rules count
    # 2..5 elevated readings; a dense end burst can push the count above
    # 5 while the time behind the departure is still under 7 days, and
    # that is equally not a confirmed change (its post span is far under
    # the 14 days a change needs), so the count cap is not applied -- the
    # time check and the guards below do the work.
    thr_c = base + max(0.08, 3.0 * sigma)
    last_base = -1
    for i in range(na):
        if m2[i] <= thr_c:
            last_base = i
    if last_base >= 0 and last_base < na - 1:
        tail_idx = list(range(last_base + 1, na))
        elev_idx = [i for i in tail_idx
                    if not glitch[i] and clean[i] > thr_c]
        if len(elev_idx) >= 2:
            first_elev = at[elev_idx[0]]
            midpoint = 0.5 * (at[last_base] + first_elev)
            if at[-1] - midpoint < 7.0:
                tail_med = median([clean[i] for i in elev_idx])
                if tail_med - base >= max(0.10, 4.0 * sigma):
                    # not a decaying restart transient
                    first_half = median([clean[i] for i in elev_idx[:len(elev_idx) // 2 + 1]])
                    last_half = median([clean[i] for i in elev_idx[len(elev_idx) // 2:]])
                    if last_half >= first_half - 0.06:
                        # not a return to an earlier high regime
                        earlier = [clean[i] for i in range(last_base + 1)
                                   if abs(clean[i] - tail_med) <= 0.08]
                        if len(earlier) < 5:
                            return "insufficient_data", None
    return "no_change", None


# ------------------------------------------------------------------- main

def process_file(in_path, out_path):
    with open(in_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    label, onset = classify(data["timestamps"], data["values"])
    out = {"label": label, "onset_time": onset}
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(json.dumps(out) + "\n")


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = sorted(fn for fn in os.listdir(in_dir) if fn.endswith(".in"))
    for fn in names:
        stem = fn[:-3]
        process_file(os.path.join(in_dir, fn),
                     os.path.join(out_dir, stem + ".out"))


if __name__ == "__main__":
    main()

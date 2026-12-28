"""
Translates motec X-Z rows to the straight/curve format that lapsim consumes.
For each following point, find the arc (radius-length pair) that is coincident current and following point, 
and tangent to the previous arc. Begin with a straight line between the first and second point

Output Columns:
SectionLength,CornerRadius,Type
"""

import csv
import math
import numpy as np
import matplotlib.pyplot as plt

from models import *
from track2 import sim_track 
from powertrain import sim_powertrain
from visualize import PSI0, visualize_on_track

INPUT_PATH = "datasets/mk12_MIS_tyler_racing_line.csv"
OUTPUT_PATH = "tracks/2022 Endurance Tyler's Line.csv"
MIN_POINT_SPACING = 5         # m; distance-based downsampling threshold
STRAIGHT_RADIUS_THRESHOLD = 1e4  # m; treat gentler curves as straight


def read_motec_columns(path, columns):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header = next(i for i, row in enumerate(rows) if row and row[0] == "Time")
    names = rows[header]
    samples = np.array([[float(v) for v in row] for row in rows[header + 2:] if row and row[0] != ""])  # skip units row, blank rows
    out = [samples[:, names.index(col)] for col in columns]

    return out


def downsample_by_distance(x, y, min_dist=MIN_POINT_SPACING):
    """Keep points spaced at least min_dist meters apart."""
    if len(x) == 0:
        return np.array([]), np.array([])

    keep_x = [x[0]]
    keep_y = [y[0]]
    min_dist_sq = min_dist * min_dist

    for xi, yi in zip(x[1:], y[1:]):
        dx = xi - keep_x[-1]
        dy = yi - keep_y[-1]
        if dx * dx + dy * dy >= min_dist_sq:
            keep_x.append(xi)
            keep_y.append(yi)

    return np.array(keep_x), np.array(keep_y)


def smooth_path(x, y, window=7):
    """Simple moving-average smoothing to remove MoTeC position jitter."""
    if len(x) < window:
        return x, y
    kernel = np.ones(window) / window
    pad = window // 2
    x_pad = np.pad(x, pad, mode="edge")
    y_pad = np.pad(y, pad, mode="edge")
    return np.convolve(x_pad, kernel, mode="valid"), np.convolve(y_pad, kernel, mode="valid")


def fit_circle_radius(x, y):
    """Least-squares (Kåsa) circle fit returning radius R."""
    xm, ym = np.mean(x), np.mean(y)
    u, v = x - xm, y - ym
    A = np.column_stack([2 * u, 2 * v, np.ones_like(u)])
    b = u**2 + v**2
    sol, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    xc, yc, c = sol
    return float(np.sqrt(max(c + xc**2 + yc**2, 1e-9)))


def points_to_sections(
    x,
    y,
    max_corner_radius=1000.0,   # m; gentler than this counts as Straight
    min_gap_length=0,        # m; absorb short straights inside a long turn
    smooth_window=1,           # points; increase if still jittery
):
    if len(x) < 3:
        return []

    # 1. Smooth and compute signed curvature kappa
    xs, ys = smooth_path(x, y, window=smooth_window)
    dx = np.gradient(xs)
    dy = np.gradient(ys)
    ddx = np.gradient(dx)
    ddy = np.gradient(dy)
    speed_cubed = np.maximum((dx**2 + dy**2) ** 1.5, 1e-9)
    kappa = (dx * ddy - dy * ddx) / speed_cubed

    # 2. Classify each point
    k_thresh = 1.0 / max_corner_radius
    labels = np.where(
        kappa > k_thresh, "Left",
        np.where(kappa < -k_thresh, "Right", "Straight")
    )

    # Group contiguous points with the same label into [start_idx, end_idx, type]
    def group_runs(lbls):
        runs = []
        start = 0
        for i in range(1, len(lbls)):
            if lbls[i] != lbls[start]:
                runs.append([start, i, lbls[start]])
                start = i
        runs.append([start, len(lbls), lbls[start]])
        return runs

    # Arc length between consecutive points
    ds = np.hypot(np.diff(x), np.diff(y))
    cum_s = np.concatenate([[0.0], np.cumsum(ds)])

    # 3. Absorb short gaps (e.g., Left -> short Straight -> Left becomes one Left)
    runs = group_runs(labels)
    changed = True
    while changed:
        changed = False
        new_runs = []
        i = 0
        while i < len(runs):
            if (
                0 < i < len(runs) - 1
                and runs[i - 1][2] == runs[i + 1][2]
                and runs[i - 1][2] != "Straight"
            ):
                seg_len = cum_s[runs[i][1] - 1] - cum_s[runs[i][0]]
                if seg_len < min_gap_length:
                    # Merge previous, gap, and next into one run
                    new_runs[-1][1] = runs[i + 1][1]
                    i += 2
                    changed = True
                    continue
            new_runs.append(runs[i])
            i += 1
        runs = new_runs

    # 4. Convert each merged run to (SectionLength, CornerRadius, Type)
    sections = []
    for start, end, turn_type in runs:
        # Include one overlapping point so total track length is preserved
        s_end = min(end, len(x) - 1)
        length = float(cum_s[s_end] - cum_s[start])
        if length < 1e-3:
            continue

        if turn_type == "Straight" or (end - start) < 3:
            sections.append((length, 0.0, "Straight"))
        else:
            radius = fit_circle_radius(x[start:end], y[start:end])
            if radius > max_corner_radius:
                sections.append((length, 0.0, "Straight"))
            else:
                sections.append((length, radius, turn_type))

    return sections

def write_lapsim_csv(path, sections):
    with open(path, mode="w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["SectionLength", "CornerRadius", "Type"])
        for length, radius, turn_type in sections:
            writer.writerow([f"{length:.6f}", f"{radius:.6f}", turn_type])


if __name__ == "__main__":
    print("== Grab Racing Line ==")

    t, x, y = read_motec_columns(
        INPUT_PATH,
        ["Time", "Chassis World Pos Z Negative", "Chassis World Pos X"],
    )
    y = -y

    #x, y = downsample_by_distance(x, y, min_dist=MIN_POINT_SPACING)
    sections = points_to_sections(x, y)
    write_lapsim_csv(OUTPUT_PATH, sections)

    print(f"[grab] wrote {len(sections)} sections to {OUTPUT_PATH}")

    limit = LapLimits()
    limit.lat = 1.8 * 9.8
    limit.lon = 1.8 * 9.8
    limit.brake = 1.8 * 9.8
    limit.accel = 220 * mk12.drivetrain_eff * mk12.FDR / (mk12.mass * mk12.wheelR)
    limit.power = 70e3   # W
    limit.motor = 6000   # rpm
    limit.regen_torque_max = lambda rpm: np.ones(np.shape(rpm)) * -50

    lap_data = sim_track("2022 Endurance Tyler's Line.csv", mk12, limit)
    lap_data = sim_powertrain(mk12, limit, lap_data)
    ax_v, ax_a = visualize_on_track(lap_data)

    plt.show()

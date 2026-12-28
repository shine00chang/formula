import csv

import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import interp1d

def read_motec_columns(path, columns):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header = next(i for i, row in enumerate(rows) if row and row[0] == "Time")
    names = rows[header]
    samples = np.array([[float(v) for v in row] for row in rows[header + 2:] if row and row[0] != ""])  # skip units row, blank rows
    out = [samples[:, names.index(col)] for col in columns]

    return out

def resample_arc_length(
    points, num_samples=None, step_size=None, closed=False, kind='linear'
):
    """Resamples an arbitrary N-dimensional polyline at uniform arc-length intervals.

    Parameters:
    -----------
    points : (N, D) array-like
        Input sequence of points (e.g., 2D or 3D coordinates).
    num_samples : int, optional
        Exact number of resampled points to generate.
    step_size : float, optional
        Target Euclidean distance between consecutive resampled points.
        (Ignored if `num_samples` is provided).
    closed : bool, default=False
    If True, connects the last point back to the first point before
        resampling
        and avoids duplicating the start/end point in the output.
    kind : str, default='linear'
        Interpolation method passed to `scipy.interpolate.interp1d`
        (e.g., 'linear', 'quadratic', 'cubic'). Use 'linear' for noisy data.

    Returns:
    --------
    resampled : (M, D) ndarray
        Uniformly spaced points along the arc length.
    ds : float
        Actual uniform step size between resampled points.
    """
    pts = np.asarray(points, dtype=float)
    if pts.ndim != 2 or len(pts) < 2:
        raise ValueError('Input `points` must be a 2D array with at least 2 points.')

    # 1. Remove consecutive duplicate points to prevent zero-length segments
    diffs = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    valid_mask = np.concatenate([[True], diffs > 1e-12])
    pts = pts[valid_mask]

    # 2. Close the loop if requested
    if closed:
        if np.linalg.norm(pts[0] - pts[-1]) > 1e-12:
            pts = np.vstack([pts, pts[0]])

    if len(pts) < 2:
        raise ValueError('Not enough distinct points to resample.')

    # 3. Compute cumulative arc length
    segment_lengths = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum_length = np.concatenate([[0.0], np.cumsum(segment_lengths)])
    total_length = cum_length[-1]

    if total_length <= 1e-12:
        return pts[:1], 0.0

    # 4. Determine target sample locations along arc length
    if num_samples is not None:
        if num_samples < 2:
            raise ValueError('`num_samples` must be at least 2.')
        # Exclude endpoint for closed loops so start and end points don't overlap
        target_s = np.linspace(0, total_length, num_samples, endpoint=not closed)
    elif step_size is not None:
        if step_size <= 0:
            raise ValueError('`step_size` must be positive.')
        num_steps = max(2, int(np.round(total_length / step_size)))
        target_s = np.linspace(
            0, total_length, num_steps + (0 if closed else 1), endpoint=not closed
        )
    else:
        # Default: preserve original point count
        target_s = np.linspace(
            0, total_length, len(pts) - (1 if closed else 0), endpoint=not closed
        )

    # 5. Interpolate each coordinate dimension against cumulative arc length
    interpolator = interp1d(
      cum_length, pts, kind=kind, axis=0, assume_sorted=True
    )
    resampled = interpolator(target_s)

    actual_ds = target_s[1] - target_s[0] if len(target_s) > 1 else 0.0
    return resampled, actual_ds


def smooth_and_curvature(points, sigma=2.0, closed=True):
    mode = 'wrap' if closed else 'nearest'
    x = gaussian_filter1d(points[:, 0], sigma=sigma, mode=mode)
    y = gaussian_filter1d(points[:, 1], sigma=sigma, mode=mode)

    dx = gaussian_filter1d(points[:, 0], sigma=sigma, order=1, mode=mode)
    dy = gaussian_filter1d(points[:, 1], sigma=sigma, order=1, mode=mode)
    ddx = gaussian_filter1d(points[:, 0], sigma=sigma, order=2, mode=mode)
    ddy = gaussian_filter1d(points[:, 1], sigma=sigma, order=2, mode=mode)

    denom = (dx**2 + dy**2) ** 1.5 + 1e-12
    kappa = (dx * ddy - dy * ddx) / denom
    return np.column_stack([x, y]), kappa


def plot_fitted_circles(raw_points, smoothed_points):
    fig, ax = plt.subplots(figsize=(9, 9))

    # 1. Plot raw input points and smoothed contour
    ax.scatter(
        raw_points[:, 0],
        raw_points[:, 1],
        c='lightgray',
        s=15,
        label='Raw Points',
        zorder=1,
    )
    ax.plot(
      smoothed_points[:, 0],
      smoothed_points[:, 1],
      'k--',
      lw=1.2,
      alpha=0.6,
      label='Smoothed Contour',
      zorder=2,
    )

    # Formatting for accurate geometric proportions
    ax.set_aspect('equal', adjustable='datalim')
    ax.grid(True, linestyle='--', alpha=0.4)
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_title('Smoothed Curvature')
    ax.legend(loc='upper right', fontsize=9, framealpha=0.9)
    plt.tight_layout()

if __name__ == "__main__":
    OUTPUT_PATH = "tracks/2022 Endurance Tyler's Line.csv"

    t, x, y = read_motec_columns(
        "datasets/mk12_MIS_tyler_racing_line.csv",
        ["Time", "Chassis World Pos Z Negative", "Chassis World Pos X"],
    )
    y = -y

    raw = np.stack((x, y), axis=1)
    resampled, _ = resample_arc_length(raw, step_size=0.5)
    _, kappa = smooth_and_curvature(resampled, sigma=3.0, closed=True)

    plot_fitted_circles(raw, resampled)
    plt.figure()
    plt.plot(range(len(kappa)), kappa)
    plt.title("Kappa over Index")

    plt.show()

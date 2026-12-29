"""Lap simulation from a sampled Motec XY racing line.

The track is discretized by distance.  Curvature supplies the local speed cap,
a backward pass accounts for braking distance, and a forward pass applies the
available power and longitudinal grip.
"""

import csv
import math
import time

import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import interp1d

from models import DT, LOG_INTERVAL_S, MAX_SIM_TIME


def sim_track(
    track_file,
    car,
    limits,
    *,
    verbose=True,
    step_size=0.5,
    smooth_sigma=0.5,  # metres
    initial_speed=15.0,
):
    """Simulate a lap on a Motec XY path.

    ``track_file`` is a Motec CSV with the same position columns used in
    test.py.  The returned ``t``, ``s``, ``v`` and ``a`` arrays include the
    initial point and the closing point of the lap.  ``torque`` and ``rpm``
    are derived outputs retained for sim_powertrain compatibility.
    """

    def log(*args, **kwargs):
        if verbose:
            print(*args, **kwargs)

    def read_motec_xy(path):
        with open(path, newline="", encoding="utf-8-sig") as f:
            rows = list(csv.reader(f))
        try:
            header = next(i for i, row in enumerate(rows) if row and row[0].strip() == "Time")
        except StopIteration as exc:
            raise ValueError(f"{path}: could not find a Motec header beginning with 'Time'") from exc

        names = [name.strip() for name in rows[header]]
        required = ["Chassis World Pos Z Negative", "Chassis World Pos X"]
        try:
            x_col = names.index(required[0])
            y_col = names.index(required[1])
        except ValueError as exc:
            raise ValueError(
                f"{path}: expected Motec columns {required!r}; got {names!r}"
            ) from exc

        samples = []
        for row in rows[header + 2:]:  # Motec units occupy the next row.
            if not row or not row[0].strip():
                continue
            try:
                samples.append((float(row[x_col]), -float(row[y_col])))
            except (ValueError, IndexError) as exc:
                raise ValueError(f"{path}: invalid XY sample on CSV row {len(samples) + header + 3}") from exc

        points = np.asarray(samples, dtype=float)
        if points.ndim != 2 or len(points) < 3:
            raise ValueError(f"{path}: need at least three valid XY samples")
        return points

    def resample_closed(points, ds):
        # Remove consecutive duplicates before building an invertible arc-length
        # parameterization, then include the closing edge in the cumulative length.
        keep = np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=1) > 1e-12]
        points = points[keep]
        if np.linalg.norm(points[0] - points[-1]) <= 1e-12:
            points = points[:-1]
        closed_points = np.vstack([points, points[0]])
        lengths = np.linalg.norm(np.diff(closed_points, axis=0), axis=1)
        cumulative = np.r_[0.0, np.cumsum(lengths)]
        total = float(cumulative[-1])
        n_intervals = max(3, int(round(total / ds)))
        sample_s = np.linspace(0.0, total, n_intervals, endpoint=False)
        xy = interp1d(cumulative, closed_points, axis=0, kind="linear")(sample_s)
        return xy, total / n_intervals

    def smooth_and_curvature(points, sigma):
        x = gaussian_filter1d(points[:, 0], sigma=sigma, mode="wrap")
        y = gaussian_filter1d(points[:, 1], sigma=sigma, mode="wrap")

        # Periodic central differences, per sample. They give exactly zero for a
        # constant, so the result does not depend on where the XY origin is.
        def d1(q):
            return 0.5 * (np.roll(q, -1) - np.roll(q, 1))

        def d2(q):
            return np.roll(q, -1) - 2.0 * q + np.roll(q, 1)

        dx, dy, ddx, ddy = d1(x), d1(y), d2(x), d2(y)
        denom = (dx * dx + dy * dy) ** 1.5 + 1e-12
        kappa = (dx * ddy - dy * ddx) / denom
        return np.column_stack((x, y)), kappa

    if step_size <= 0 or smooth_sigma < 0:
        raise ValueError("step_size must be positive and smooth_sigma must be nonnegative")

    wall_start = time.perf_counter()
    log("=" * 60)
    log(f"[track] reading Motec XY path: {track_file}")
    raw_xy = read_motec_xy(track_file)
    xy, ds = resample_closed(raw_xy, step_size)
    xy, kappa = smooth_and_curvature(xy, smooth_sigma / ds)
    n = len(xy)
    total_length = n * ds

    if limits.lat <= 0 or limits.lon <= 0 or limits.accel <= 0:
        raise ValueError("limits.lat, limits.lon, and limits.accel must be positive")

    rpm_to_v = lambda rpm: rpm * 2 * np.pi / 60 * car.wheelR / car.FDR
    v_to_rpm = lambda v: 60 * v * car.FDR / (2 * np.pi * car.wheelR)
    v_motor_max = rpm_to_v(limits.motor)
    v_cap = np.full(n, v_motor_max, dtype=float)
    curved = np.abs(kappa) > 1e-12
    v_cap[curved] = np.minimum(
        v_cap[curved], np.sqrt(limits.lat / np.abs(kappa[curved]))
    )

    # Extras for debug
    # plt.figure()
    # plt.plot(np.arange(n) * ds, v_cap, linestyle="--")
    # plt.title("distance sim vcap")

    drag_coeff = 0.5 * 1.2 * car.coeff_drag_area / car.mass
    rolling_accel = car.coeff_rolling_resistance * 9.8

    def resistance(v):
        return drag_coeff * v * v + rolling_accel

    # Backward braking pass over repeated copies of the closed lap. Repetition
    # lets the speed constraint propagate across the start/finish seam.
    brake_cap = np.tile(v_cap, 4)
    for i in range(len(brake_cap) - 2, -1, -1):
        j = i % n
        k = (i + 1) % n
        v_ref = min(brake_cap[i], brake_cap[i + 1])
        a_lat = v_ref * v_ref * abs(kappa[k])
        grip_fraction = math.sqrt(max(0.0, 1.0 - (a_lat / limits.lat) ** 2))
        tire_brake = min(abs(limits.brake), limits.lon * grip_fraction)
        max_decel = tire_brake + resistance(v_ref)
        brake_cap[i] = min(brake_cap[i], math.sqrt(max(0.0, brake_cap[i + 1] ** 2 + 2 * max_decel * ds)))
    v_cap = brake_cap[2 * n:3 * n].copy()

    #plt.plot(np.arange(n) * ds, v_cap, linestyle="-")

    # Forward distance pass. The earlier cap pass ensures each upcoming speed
    # is reachable under braking; this pass limits acceleration and power.
    v = np.empty(n + 1, dtype=float)
    a = np.empty(n + 1, dtype=float)
    t = np.zeros(n + 1, dtype=float)
    s = np.arange(n + 1, dtype=float) * ds
    v[0] = min(max(float(initial_speed), 0.0), v_cap[0])
    log_every = max(1, int(round(LOG_INTERVAL_S / DT)))

    for i in range(n):
        j = (i + 1) % n
        v0 = v[i]
        a_lat = v0 * v0 * abs(kappa[i])
        grip_fraction = math.sqrt(max(0.0, 1.0 - (a_lat / limits.lat) ** 2))
        a_tire = limits.lon * grip_fraction
        a_pack = limits.pack_limited_accel(v_to_rpm(v0), car)
        a_drive = min(limits.accel, a_tire, a_pack) - resistance(v0)
        v_accel = math.sqrt(max(0.0, v0 * v0 + 2 * max(a_drive, 0.0) * ds))
        v[i + 1] = min(v_accel, v_cap[j])

        a[i] = (v[i + 1] ** 2 - v0 ** 2) / (2 * ds)
        mean_v = 0.5 * (v0 + v[i + 1])
        if mean_v <= 1e-9:
            raise RuntimeError(
                f"vehicle cannot advance at s={s[i]:.1f} m; check the speed/acceleration limits"
            )
        dt_step = ds / mean_v
        t[i + 1] = t[i] + dt_step

        if t[i + 1] > MAX_SIM_TIME:
            raise RuntimeError(f"Sim exceeded {MAX_SIM_TIME:.0f} s before completing the lap")
        if verbose and (i + 1) % log_every == 0:
            log(f"[track] t={t[i + 1]:7.1f} s | s={s[i + 1]:8.1f}/{total_length:.1f} m | v={v[i + 1]:5.1f} m/s")

    # The geometry closes at the initial position; speed is left as the result
    # of the final distance step (the lap starts at initial_speed, as before).
    a[-1] = a[-2]

    # Keep visualize_on_track compatible by exposing the sampled geometry as
    # short constant-curvature sections. These are outputs, not simulation state.
    sections = []
    for curvature in kappa:
        radius = 1.0 / abs(curvature) if abs(curvature) > 1e-12 else 0.0
        turn_type = "straight" if radius == 0.0 else ("left" if curvature > 0 else "right")
        sections.append({
            "length_track": ds,
            "radius_track": radius,
            "type": turn_type,
            "length": ds,
            "radius": radius,
            "Da": np.zeros(2),
            "Db": np.zeros(2),
        })

    wall = time.perf_counter() - wall_start
    log(f"[track] END: lap time {t[-1]:.2f} s, {n} distance steps, {total_length:.1f} m, solved in {wall:.2f} s wall time")


    #plt.plot(np.arange(n) * ds, v[:-1], linestyle="-")


    return {
        "t": t,
        "s": s,
        "v": v,
        "a": a,
        "points": np.vstack((xy, xy[0])),
        "kappa": np.append(kappa, kappa[-1])
    }

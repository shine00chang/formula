import csv
import copy
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.collections import LineCollection

from track import sim_track
from track2 import sim_track as sim_track2
from post import sim_post
from models import *
from lap_space import score_function, other_schools


TRACK_FILE = "datasets/mk12_MIS_tyler_racing_line.csv"

def parse_motec_csv(filepath, channels):
    """
    Parses a MoTeC i2 exported CSV file and returns selected channels as 1D NumPy arrays.

    Args:
        filepath (str): Path to the MoTeC .csv file.
        channels (list[str]): List of channel names to extract (e.g., ['Time', 'torque']).

    Returns:
        dict[str, np.ndarray]: Dictionary mapping requested channel names to 1D NumPy arrays.
        dict[str, str]: Dictionary mapping requested channel names to their units.
    """
    with open(filepath, mode="r", encoding="utf-8-sig", errors="replace") as f:
        reader = csv.reader(f)
        header_row = None
        units_row = None

        # 1. Scan past metadata until we hit the channel header row (starts with 'Time')
        for row in reader:
            if row and row[0].strip().strip('"').lower() == "time":
                header_row = [col.strip().strip('"') for col in row]
                units_row = [col.strip().strip('"') for col in next(reader)]
                break

        if header_row is None:
            raise ValueError("Could not find 'Time' header row in MoTeC CSV.")

        # 2. Build case-insensitive lookup map of available columns
        col_lookup = {name.lower(): idx for idx, name in enumerate(header_row)}
        target_indices = {}
        units = {}

        for ch in channels:
            key = ch.lower()
            if key not in col_lookup:
                raise KeyError(f"Channel '{ch}' not found. Available channels: {header_row}")
            idx = col_lookup[key]
            target_indices[ch] = idx
            units[ch] = units_row[idx] if idx < len(units_row) else ""

        # 3. Read numeric rows for selected columns only
        buffers = {ch: [] for ch in channels}
        for row in reader:
            if not row or not row[0].strip():
                continue  # skip blank lines
            for ch, idx in target_indices.items():
                val_str = row[idx].strip().strip('"') if idx < len(row) else ""
                buffers[ch].append(float(val_str) if val_str != "" else np.nan)

    arrays = {ch: np.asarray(vals, dtype=np.float64) for ch, vals in buffers.items()}
    return arrays, units


def correlate(files, car, limits):

    points = []

    for filename, limit in zip(files, limits):
        print(f"[correlate] using file:\t'{filename}'...")
        raw_data, units = parse_motec_csv(f"datasets/{filename}", ["Time", "Engine Torque", "Engine RPM"])

        print("[correlate] running lap sim...")
        lap_data = sim_track(TRACK_FILE, car, limit, verbose=False)
        lap_data = sim_post(car, limit, lap_data)

        torque= raw_data["Engine Torque"]
        t     = raw_data["Time"]
        rpm   = raw_data["Engine RPM"]
        v     = raw_data["Engine RPM"] * 2 * np.pi / 60 * car.wheelR / car.FDR
        dvdt  = np.gradient(v, t)
        lon_a = np.where(torque > 0, torque * car.drivetrain_eff * car.FDR / (car.mass * car.wheelR), dvdt)
        dt    = np.diff(t, append=t[-1])

        AS_data = {
            "t": raw_data["Time"],
            "s": np.trapezoid(v, dt),
            "v": v,
            "a": lon_a,
        }

        print("[correlate] simulating powertrain on AS data...")
        AS_data = sim_post(car, limit, AS_data)

        print("[correlate] done. plotting...")
        points.append((
        {
            "energy_used":  AS_data["energy_used"] / 3600, # J -> Wh
            "lap_time":     AS_data.get("lap_time", AS_data["t"][-1]), # s, last timestamp = lap time
            "label": filename
        },{
            "energy_used":  lap_data["energy_used"] / 3600, # J -> Wh
            "lap_time":     lap_data.get("lap_time", lap_data["t"][-1]), # s, last timestamp = lap time
            "label": "sim"
        }
        ))

    # == Plotting ==
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.set_box_aspect(1)

    # Other Schools
    ax.scatter(
        [p["energy_used"] for p in other_schools], 
        [p["lap_time"] for p in other_schools],
        c="b", marker='x')
    for p in other_schools:
        ax.annotate(p["label"], (p["energy_used"], p["lap_time"]))

    for AS, sim in points:
        ax.plot(
            [AS["energy_used"], sim["energy_used"]], 
            [AS["lap_time"], sim["lap_time"]], 
            c="r")
        ax.plot(AS["energy_used"], AS["lap_time"], marker="o", c="r")
        ax.plot(sim["energy_used"], sim["lap_time"], marker="x", c="r")
        ax.annotate(AS["label"], (AS["energy_used"], AS["lap_time"]))

    # == Score surface  ==
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    x = np.linspace(xlim[0], xlim[1], 100)
    y = np.linspace(ylim[0], ylim[1], 100)
    X, Y = np.meshgrid(x, y)
    Z = score_function(X,Y)

    # x and y are bounds, so z should be the value *inside* those bounds.
    # Therefore, remove the last value from the z array.
    Z = Z[:-1, :-1]
    levels = ticker.MaxNLocator(nbins=15).tick_values(Z.min(), Z.max())


    # pick the desired colormap, sensible levels, and define a normalization
    # instance which takes data values and translates those into levels.
    cmap = plt.colormaps['inferno']
    # score_surface = ax.pcolormesh(X, Y, Z, cmap=cmap, norm=norm, zorder=0)

    # contours are *point* based plots, so convert our bound into point
    # centers
    dx = x[1]-x[0]
    dy = y[1]-y[0]
    score_surface = ax.contourf(X[:-1, :-1] + dx/2.,
                      Y[:-1, :-1] + dy/2., 
                      Z,
                      levels=levels,
                      cmap=cmap,
                      zorder=0)

    fig.colorbar(score_surface, ax=ax, label="score")

    ax.set_xlabel("Energy used (Wh)")
    ax.set_ylabel("Lap time (s)")
    ax.set_title("Lap time vs. energy used")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()


def compare(filename, car, limit):
    print(f"[compare] using file:\t'{filename}'...")
    raw_data, units = parse_motec_csv(f"datasets/{filename}", ["Time", "Engine Torque", "Engine RPM"])

    torque= raw_data["Engine Torque"]
    t     = raw_data["Time"]
    rpm   = raw_data["Engine RPM"]
    v     = raw_data["Engine RPM"] * 2 * np.pi / 60 * car.wheelR / car.FDR
    dvdt  = np.gradient(v, t)
    lon_a = np.where(torque > 0, torque * car.drivetrain_eff * car.FDR / (car.mass * car.wheelR), dvdt)
    s     = np.r_[0.0, np.cumsum(0.5 * (v[:-1] + v[1:]) * np.diff(t))]

    AS_data = {
        "t": raw_data["Time"],
        "s": s,
        "v": v,
        "a": lon_a,
    }

    print("[compare] simulating powertrain on AS data...")
    AS_data = sim_post(car, limit, AS_data)

    print("[compare] running lap sim...")
    lap_data1 = sim_track(TRACK_FILE, car, limit, verbose=False)
    lap_data2 = sim_track2("2022 Endurance.csv", car, limit, verbose=False)
    lap_data1 = sim_post(car, limit, lap_data1)
    lap_data2 = sim_post(car, limit, lap_data2)

    # Calculate longitudinal speed [mph] and longitudinal acceleration [G] for both datasets
    M_S_TO_MPH = 2.23693629
    G_ACCEL = 9.81
    for d in (AS_data, lap_data1, lap_data2):
        wheel_omega = (d["rpm"] * 2 * np.pi / 60.0) / car.FDR  # rad/s
        v_ms = wheel_omega * car.wheelR                         # m/s
        d["speed_mph"] = v_ms * M_S_TO_MPH

    dvdt  = np.gradient(AS_data["speed_mph"] / M_S_TO_MPH, AS_data["t"]) / 9.8
    AS_data["accel_g"] = np.where(raw_data["Engine Torque"] > 0,
                                  raw_data["Engine Torque"] * car.drivetrain_eff * car.FDR / (car.mass * car.wheelR * 9.8), dvdt)
    lap_data1["accel_g"] = lap_data1["a"] / 9.8
    lap_data2["accel_g"] = lap_data2["a"] / 9.8

    # Calculate Lateral Gs for AS and lap1
    lap_data1["lat_g"] = lap_data1["v"] ** 2 * lap_data1["kappa"] / 9.8
    AS_data["lat_g"] = AS_data["v"] ** 2 * np.interp(AS_data["s"], lap_data1["s"], lap_data1["kappa"]) / 9.8
 
    print("[compare] done. plotting...")

    t_as = AS_data["t"]

    # (label, data, time, linestyle, color)
    sets = [
        ("AS", AS_data, t_as, "--", "tab:blue"),
        ("Lap Sim", lap_data1, lap_data1["t"], "-", "tab:red"),
        #    ("Lap Sim 2", lap_data2, lap_data2["t"], "-.", "tab:purple"),
    ]

    fig1, ax1 = plt.subplots(figsize=(14, 7))
    ax1.plot(lap_data1["s"], lap_data1["lat_g"], label="lap sim")
    ax1.plot(AS_data["s"], AS_data["lat_g"], label="tyler")
    ax1.axhline(0, color="k", linewidth=0.5)
    ax1.set_title("Lateral G's")
    ax1.set_xlabel("distance [s]")
    ax1.set_ylabel("lateral accel [G]")
    ax1.legend()

    fig2, ax2 = plt.subplots(figsize=(14, 7))
    ax2.plot(lap_data1["s"], np.abs(lap_data1["kappa"]))
    ax2.axhline(0, color="k", linewidth=0.5)
    ax2.set_title("Curvature")
    ax2.set_xlabel("distance [m]")
    ax2.set_ylabel("Curvature [1/m]")

    # == Figure 3: Overlaid pack power ==
    # fig3, ax3 = plt.subplots(figsize=(14, 7))
    # for name, d, t, ls, color in sets:
    #     ax3.plot(t, d["pack_power"] / 1000, color=color, linestyle=ls,
    #              linewidth=0.7, label=f"{name} Power")
    # ax3.axhline(0, color="k", linewidth=0.5)
    # ax3.set_ylabel("Pack power (kW)")
    # ax3.set_xlabel("Time (s)")
    # ax3.grid(True, alpha=0.3)
    # ax3.legend(loc="upper right", frameon=True)
    # ax3.set_title(
    #     f"[{filename}] Pack power over lap | "
    #     f"Net energy — AS: {AS_data['energy_used'] / 3.6e6:.3f} kWh, "
    #     f"Lap Sim: {lap_data1['energy_used'] / 3.6e6:.3f} kWh, "
    #     f"Lap Sim 2: {lap_data2['energy_used'] / 3.6e6:.3f} kWh"
    # )
    # fig3.tight_layout()

    # == Figure 4: Overlaid pack current and voltage ==
    # fig4, ax4 = plt.subplots(figsize=(14, 7))
    # ax4_v = ax4.twinx()
    # lines4 = []
    # for name, d, t, ls, color in sets:
    #     (i_line,) = ax4.plot(t, d["current"], color=color, linestyle=ls,
    #                          linewidth=0.7, label=f"{name} Current")
    #     (v_line,) = ax4_v.plot(t, d["voltage"], color=color, linestyle=ls,
    #                            linewidth=0.7, alpha=0.65, label=f"{name} Voltage")
    #     lines4.extend([i_line, v_line])
    # ax4.set_ylabel("Current (A)")
    # ax4_v.set_ylabel("Voltage (V)")
    # ax4.set_xlabel("Time (s)")
    # ax4.set_title(f"[{filename}] Pack current and voltage")
    # ax4.grid(True, alpha=0.3)
    # ax4.legend(handles=lines4, loc="upper right", ncol=2, frameon=True)
    # fig4.tight_layout()

    # == Figure 5: Speed and acceleration over time ==
    fig5, axes5 = plt.subplots(2, 1, figsize=(14, 9), sharex=True)
    for name, d, t, ls, color in sets:
        axes5[0].plot(t, d["speed_mph"], color=color, linestyle=ls,
                      linewidth=0.7, label=name)
        axes5[1].plot(t, d["accel_g"], color=color, linestyle=ls,
                      linewidth=0.7, label=name)
    axes5[0].set_ylabel("Speed (mph)")
    axes5[0].set_title(f"[{filename}] Longitudinal speed and acceleration over time")
    axes5[0].grid(True, alpha=0.3)
    axes5[0].legend(loc="upper right", frameon=True)
    axes5[1].axhline(0, color="k", linestyle="--", linewidth=0.5)
    axes5[1].set_ylabel("Long. Accel (G)")
    axes5[1].set_xlabel("Time (s)")
    axes5[1].grid(True, alpha=0.3)
    axes5[1].legend(loc="upper right", frameon=True)
    fig5.tight_layout()

    # == Figure 7: Speed and longitudinal acceleration by distance ==
    fig7, axes7 = plt.subplots(2, 1, figsize=(14, 9), sharex=True)
    for name, d, t, ls, color in sets:
        axes7[0].plot(
            d["s"], d["speed_mph"], color=color, linestyle=ls, linewidth=0.7, label=name
        )
        axes7[1].plot(
            d["s"], d["accel_g"], color=color, linestyle=ls, linewidth=0.7, label=name
        )

    axes7[0].set_ylabel("Speed (mph)")
    axes7[0].set_title(f"[{filename}] Speed by distance")
    axes7[0].grid(True, alpha=0.3)
    axes7[0].legend(loc="upper right", frameon=True)
    axes7[1].axhline(0, color="k", linestyle="--", linewidth=0.5)
    axes7[1].set_ylabel("Long. Accel (G)")
    axes7[1].set_xlabel("Distance along lap (m)")
    axes7[1].set_title("Longitudinal acceleration by distance")
    axes7[1].grid(True, alpha=0.3)
    axes7[1].legend(loc="upper right", frameon=True)
    fig7.tight_layout()

    #compare_on_track(lap_data, AS_data)

def compare_on_track(lap_data, AS_data):
    # == Track Plots ==
    points = np.asarray(lap_data["points"], dtype=float)
    lap_s = np.asarray(lap_data["s"], dtype=float)
    as_s = np.asarray(AS_data["s"], dtype=float)
    as_a = np.asarray(AS_data["a"], dtype=float)

    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError('lap_data["points"] must have shape (N, 2)')
    if len(points) != len(lap_s):
        raise ValueError('lap_data["points"] and lap_data["s"] must have the same length')
    if len(as_s) != len(as_a):
        raise ValueError('AS_data["s"] and AS_data["a"] must have the same length')
    if len(as_s) < 2 or np.any(~np.isfinite(as_s)) or np.any(~np.isfinite(as_a)):
        raise ValueError('AS distance and acceleration must contain at least two finite samples')

    # np.interp needs ascending sample positions. Collapse duplicate distances,
    # which can occur if the recorded car is stopped at a sample.
    order = np.argsort(as_s)
    as_s_sorted = as_s[order]
    as_a_sorted = as_a[order]
    as_s_unique, first = np.unique(as_s_sorted, return_index=True)
    as_a_unique = as_a_sorted[first]
    AS_interp_a = np.interp(lap_s, as_s_unique, as_a_unique)

    # Closed centerline: color each point-to-next-point segment, including the
    # final segment back to the start.
    segments = np.stack([points, np.roll(points, -1, axis=0)], axis=1)

    # plots some time series onto racing line 
    def plot_along_track(values, label, title, cmap, norm):
        fig, ax = plt.subplots(figsize=(12, 8))
        ax.set_facecolor('black')
        ax.set_aspect("equal")
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        ax.set_title(title)
        ax.grid(True, alpha=0.3)

        lc = LineCollection(segments, cmap=cmap, norm=norm, linewidth=6)
        values = np.asarray(values, dtype=float)
        if len(values) != len(points):
            raise ValueError("track color values must have one value per lap point")
        lc.set_array(0.5 * (values + np.roll(values, -1)))
        ax.add_collection(lc)
        ax.plot(segments[0][0][0], segments[0][0][1], "ko", markersize=6, label="Start")
        ax.autoscale_view()
        ax.legend(loc="upper right")

        fig.colorbar(lc, ax=ax, label=label)
        fig.tight_layout()

        return ax

    # longitudinal acceleration (green = accelerating, red = braking, centered on zero)
    a_lim = max(float(np.abs(lap_data["a"]).max()), float(np.abs(AS_interp_a).max()), 1e-9)
    norm = plt.Normalize(-a_lim, a_lim)
    ax_sim = plot_along_track(
        lap_data["a"], "Longitudinal acceleration (m/s²)",
        "Lap Sim longitudinal acceleration", "RdYlGn", norm
    )
    ax_as = plot_along_track(
        AS_interp_a, "Longitudinal acceleration (m/s²)",
        "AS longitudinal acceleration interpolated to Lap Sim points", "RdYlGn", norm
    )

    return ax_sim, ax_as

def make_histogram(t, values, *args, plot=False, xlabel="Value", **kwargs):
    durations, bin_edges = np.histogram(values, *args, **kwargs)

    # Plot
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    bin_widths = np.diff(bin_edges)

    if not plot:
        return durations, bin_edges

    plt.figure(figsize=(8, 4))
    plt.bar(bin_centers, durations, width=bin_widths * 0.9, edgecolor="black")
    plt.xlabel(xlabel)
    plt.ylabel("Total Duration [s]")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    return durations, bin_edges

def grab_limit(filename, car):
    # Dynamically find the representative LapLimit object for Tyler's runs
    # Torque: Highest 
    # Brake: Highest negative longitudinal acceleration bin where Tyler spends more than 2s in.
    limit = LapLimits()

    raw_data, units = parse_motec_csv(f"datasets/{filename}", ["Time", "Engine Torque", "Engine RPM"])

    torque = raw_data["Engine Torque"]
    t     = raw_data["Time"]
    rpm   = raw_data["Engine RPM"]
    v     = raw_data["Engine RPM"] * 2 * np.pi / 60 * car.wheelR / car.FDR
    dvdt  = np.gradient(v, t) / 9.8
    lon_a = np.where(torque > 0, torque * car.drivetrain_eff * car.FDR / (car.mass * car.wheelR * 9.8), dvdt)
    dt    = np.diff(t, append=t[-1])

    print(150 * car.drivetrain_eff * car.FDR / (car.mass * car.wheelR * 9.8))
    durations, bin_edges = make_histogram(t, lon_a, xlabel="Lon. Accel. (G)", bins=40, range=(-2, 2), weights=dt, plot=True)

    limit.brake = -bin_edges[np.where(np.cumsum(durations) > 2)[0][0]] * 9.8
    limit.accel = bin_edges[40-np.where(np.cumsum(durations[::-1]) > 2)[0][0]] * 9.8

    if limit.brake < 0.2*9.8:
        print(f"[grab limit] WARNING: detected brake limit is {limit.brake / 9.8:.2f}G. defaulting to 0.2G")
        limit.brake = 0.2 * 9.8

    limit.lat = 1.5 * 9.8
    limit.lon = 1.8 * 9.8
    limit.power = 70e3   # W
    limit.motor = 6000   # rpm
    regen_torque_max = np.min(torque)
    limit.regen_torque_max = lambda rpm: np.ones(np.shape(rpm)) * regen_torque_max

    print(f"[grab limit] output limit for file {filename}")
    print(limit)

    return limit

if __name__ == "__main__":
    torque_to_g = lambda torque: torque * mk12.drivetrain_eff * mk12.FDR / (mk12.mass * mk12.wheelR)

    files = [
        "mk12_endurance_150nm_conserve.csv",
        "mk12_endurance_150nm_fullpush.csv",
        "mk12_endurance_150nm_standard.csv",
        "mk12_endurance_220nm_coasting.csv",
        "mk12_endurance_220nm_fullpush.csv"
    ]
    limits = [grab_limit(file, mk12) for file in files]
    #correlate(files, mk12, limits)

    i = files.index("mk12_endurance_220nm_fullpush.csv")
    compare(files[i], mk12, limits[i])

    plt.show()

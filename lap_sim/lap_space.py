import copy
import csv
import glob
import os
import time
from datetime import datetime

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

import lap_sim 
from models import mk12

# First creates the search space. 
# Given search space limits and axis fidelity, creates limit objects where each axis A spans 
# from lim_min.A to lim_max.A, with n_per_axis points (n_per_axis - 1 subdivisions).
def lap_space_scan (limits_min, limits_max, n_per_axis, car):

    if n_per_axis < 2:
        raise ValueError("n_per_axis must be at least 2 (one point for the min, one for the max)")
    
    # 1. Create search space
    lim_space = [limits_min]

    # Accel Axis
    d = (limits_max.accel - limits_min.accel) / (n_per_axis-1)
    if limits_max.accel != limits_min.accel:
        print("[scan] using axis accel")
        for i in range(n_per_axis):
            lim = copy.copy(limits_min) # clone
            lim.accel = limits_min.accel + d * i
            lim_space.append(lim)

    # Power Axis
    if limits_max.power != limits_min.power:
        print("[scan] using axis power")
        d = (limits_max.power - limits_min.power) / (n_per_axis-1)
        out = []
        for i in range(n_per_axis):
            for lim in lim_space:
                lim = copy.copy(lim) # clone, so every point is its own object
                lim.power = limits_min.power + d * i
                out.append(lim)
        lim_space = out

    # Brake Axis
    if limits_max.brake != limits_min.brake:
        print("[scan] using axis brake")
        d = (limits_max.brake - limits_min.brake) / (n_per_axis-1)
        out = []
        for i in range(n_per_axis):
            for lim in lim_space:
                lim = copy.copy(lim) # clone, so every point is its own object
                lim.brake = limits_min.brake + d * i
                out.append(lim)
        lim_space = out

    # Max Speed Axis
    if limits_max.motor != limits_min.motor:
        print("[scan] using axis motor")
        d = (limits_max.motor - limits_min.motor) / (n_per_axis-1)
        out = []
        for i in range(n_per_axis):
            for lim in lim_space:
                lim = copy.copy(lim) # clone, so every point is its own object
                lim.motor = limits_min.motor + d * i
                out.append(lim)
        lim_space = out

    # Regen Axis
    if isinstance(limits_min.regen_torque_max, list):
        print("[scan] using axis regen")
        out = []
        for f in limits_min.regen_torque_max:
            for lim in lim_space:
                lim = copy.copy(lim) # clone, so every point is its own object
                lim.regen_torque_max = f
                out.append(lim)
        lim_space = out

    # 2. Run search
    track = "datasets/mk12_MIS_tyler_racing_line.csv"

    # Convenience function maps relevant inputs and outputs only relevant outputs
    def lap_wrapper (lim):
        out = lap_sim.sim_track(track, car, lim, verbose=False)
        out = lap_sim.sim_post(car, lim, out, verbose=False)
        return {
            "power": lim.power,
            "accel": lim.accel, #m/s2, convert back into Nm
            "brake": lim.brake, #m/s2, convert back into Nm
            "motor": lim.motor, #m/s2, convert back into Nm
#            "regen_torque": lim.regen_torque, #Nm
            "energy_used":  out["energy_used"] / 3600, # J -> Wh
            "lap_time":     out.get("lap_time", out["t"][-1]), # s, last timestamp = lap time
            "current_rms":  out["current_rms"],
            "pack_heat":    out["pack_heat"],
            "motor_heat":   out["motor_heat"],
            "inverter_heat": out["inverter_heat"],
        }

    # Run search.
    # drop if lap sim errors out
    points = []
    n_total = len(lim_space)
    n_dropped = 0
    print(f"[scan] START: {n_total} points")
    wall_start = time.perf_counter()

    for k, lim in enumerate(lim_space, start=1):
        try:
            point = lap_wrapper(lim)
        except Exception as e:
            n_dropped += 1
            print(f"[scan] dropped point {k}/{n_total}: {e}")
            continue
        points.append(point)

        if k % 10 == 0 or k == n_total:
            print(f"[scan] {k}/{n_total} done")

    wall = time.perf_counter() - wall_start
    print(f"[scan] END: {len(points)} points kept, {n_dropped} dropped, solved in {wall:.1f} s wall time")

    # Write output CSV
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    filename = f"lap_space_out/lap_space_out_{timestamp}.csv"
    print(f"[scan] writing output points in {filename}...")
    headers = list(points[0].keys())
    with open(filename, mode="w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=headers)
        writer.writeheader()
        
        for point in points:
            formatted = {
                key: f"{val:.2f}" if isinstance(val, float) else val
                for key, val in point.items()
            }
            writer.writerow(formatted)

    print(f"[scan] writing done.")

    return points



def score_function (energy, lap_time):
    # using 2026 results
    t_min = 1312;
    t_max = t_min * 1.45; 
    e_max = 0.797;
    e_min = 0.289;
    E_min = 2.84; #kWh

    t_us = lap_time * 22
    score_time = np.where(
        t_us < t_min * 1.45, 
        250 * (np.fmax(t_max, t_us) / t_us - 1) / 0.45,
        0)
    score_laps = 25; # assume we finish XD
    E_us = energy * 22 / 1000; #kWh
    e_us = (np.fmin(t_us, t_min) / t_us) * (np.fmin(E_us, E_min) / E_us);
    score_eff = np.where(
        t_us < t_min * 1.45,
        100 * (e_us  - np.fmin(e_min, e_us) ) / (np.fmax(e_us, e_max) - np.fmin(e_min, e_us)),
        0)

    return score_eff + score_time + score_laps


other_schools = [
    # {
    #     "energy_used": 138.7,
    #     "lap_time": 90.4,
    #     "label": "Mk11"
    # },
    {
        "energy_used":  241,
        "lap_time": 59.65,
        "label": "OSU"
    },
    {
        "energy_used":  148,
        "lap_time": 65.19,
        "label": "UPitt"
    },
    {
        "energy_used":  212,
        "lap_time": 63.4,
        "label": "SLO"
    },
    {
        "energy_used":  212,
        "lap_time": 69,
        "label": "UPenn"
    },
    {
        "energy_used":  240,
        "lap_time": 67.042,
        "label": "CMU"
    },
    {
        "energy_used":  189,
        "lap_time": 69.78,
        "label": "UWM"
    },
    {
        "energy_used":  266,
        "lap_time": 70.11,
        "label": "Texas A&M"
    },
]

def lap_space_visualize (points, score_function, size_axis="power", color_axis="power", other_points=[]):
    # Plots:
    # - Plot lap_time over energy_used as a scatter plot
    #   Color shows the power limit and marker size shows the accel limit, so each dot can be traced
    #   back to the limits that produced it.
    # if not points:
    #     print("[scan] no points to plot")
    #     return
    
    other_points = other_points + other_schools

    correlate_files = sorted(glob.glob(os.path.join(
        os.path.dirname(__file__), "correlate_points_????-??-??.csv"
    )))
    correlate_points = []
    if correlate_files:
        correlate_path = correlate_files[-1]
        with open(correlate_path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                try:
                    correlate_points.append({
                        "label": row.get("label", "AS"),
                        "energy_used": float(row["energy_used"]),
                        "lap_time": float(row["lap_time"]),
                    })
                except (KeyError, TypeError, ValueError):
                    print(f"[lap space] skipping invalid AS point row: {row}")
    else:
        print(f"[lap space] no dated correlate_points CSV found in {os.path.dirname(__file__)}")

    energy = np.array([p["energy_used"] for p in points])            # Wh
    lap_time = np.array([p["lap_time"] for p in points])             # s
    axes = {
        "power": np.array([p["power"] for p in points]) / 1000,   # kW
        "brake": np.array([p["brake"] for p in points]) / 9.8,     # G
        "accel": np.array([p["accel"] for p in points]) / 9.8, # G
        "motor": np.array([p["motor"] for p in points]),             # rpm
#        "regen": np.array([p["regen_torque"] for p in points]),             # Nm
    }
    axes_label = {
        "power": "Power (kW)",
        "brake": "Braking Acceleration (G)",
        "accel": "Acceleration (G)",
        "motor": "Max Speed (rpm)",
        "regen": "Regen Torque (Nm)"
    }



    # == Plotting ==
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.set_box_aspect(1)

    # # Non-lap-sim points
    # ax.scatter(
    #     [p["energy_used"] for p in AS_points], 
    #     [p["lap_time"] for p in AS_points],
    #     c="r", marker='x', label="AS Mk11")
    ax.scatter(
        [p["energy_used"] for p in other_points], 
        [p["lap_time"] for p in other_points],
        c="b", marker='x')
    for p in other_points:
        ax.annotate(p["label"], (p["energy_used"], p["lap_time"]))

    if correlate_points:
        ax.scatter(
            [p["energy_used"] for p in correlate_points],
            [p["lap_time"] for p in correlate_points],
            c="red", marker="x", s=90, linewidths=2, label="AS",
        )
        for p in correlate_points:
            ax.annotate(p["label"], (p["energy_used"], p["lap_time"]), color="red")

    # Lap-sim points
    # marker size: 30 (lowest accel limit) to 150 (highest)
    ax_min, ax_max = axes[size_axis].min(), axes[size_axis].max()
    if ax_max > ax_min:
        sizes = 30 + 120 * (axes[size_axis] - ax_min) / (ax_max - ax_min)
    else:
        sizes = np.full_like(axes[size_axis], 80.0)
    # size legend
    if ax_max > ax_min:
        for val, size in ((ax_min, 30), (0.5 * (ax_min + ax_max), 90), (ax_max, 150)):
            ax.scatter([], [], s=size, color="gray", edgecolors="k", linewidths=0.4, label=f"{val:.1f}")

    sc = ax.scatter(energy, lap_time, c=axes[color_axis], s=sizes, cmap="plasma",
                    edgecolors="k", linewidths=0.4)
    ax.legend(labelspacing=0.1, title=axes_label[size_axis], title_fontsize=10,
              bbox_to_anchor=(-0.1, 0.1), loc="lower right", borderaxespad=0)
    fig.colorbar(sc, ax=ax, label=axes_label[color_axis])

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



if __name__ == "__main__":
    print("==Lap Optimizer==")

    # Define seach space
    limit_min = lap_sim.LapLimits()
    limit_min.lat = 1.3 * 9.8
    limit_min.lon = 1.8 * 9.8
    limit_min.brake = 0.4 * 9.8
    limit_min.accel = 150 * mk12.FDR / (mk12.mass * mk12.wheelR)
    limit_min.power = 70e3   # W
    limit_min.motor = 6000   # rpm
    limit_min.regen_torque_max = [
    #    lambda rpm: -mk12.charge_current_max * mk12.pack_voltage() / (2 * np.pi / 60 * rpm),
        lambda rpm: np.ones(np.shape(rpm)) * -30,
        lambda rpm: np.zeros(np.shape(rpm))
    ]
    #limit_min.regen_torque_max = lambda rpm: np.ones(np.shape(rpm)) * -40

    limit_max = copy.copy(limit_min)
    limit_max.brake = 1.5 * 9.8

    # Run
    points = lap_space_scan(limit_min, limit_max, 10, mk12)
    lap_space_visualize(points, score_function, "motor", "brake")

    plt.show()

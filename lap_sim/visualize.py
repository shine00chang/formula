import math

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

from models import *

PSI0 = -np.pi/2

def visualize(data):
    # Plots to make
    # - 2-row subplot of power, rpm, and torque, with rpm and torque on the same graph
    # - Pack power over time graph
    # - A 2D drawing of the track, with the line being a gradient where the color indicates the speed of the car.
    # - The same 2D drawing but with the gradient being the logitudinal acceleration of the car
    t = data["t"]

    # == 2-row subplot: pack power on top, rpm and torque sharing one graph below ==
    fig, (ax_power, ax_rpm) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)

    ax_power.plot(t, data["pack_power"] / 1000, color="tab:green")
    ax_power.axhline(0, color="k", linewidth=0.5)
    ax_power.set_ylabel("Pack power (kW)")
    ax_power.set_title("Power, motor speed and torque over lap")
    ax_power.grid(True, alpha=0.3)

    ax_torque = ax_rpm.twinx()
    (rpm_line,) = ax_rpm.plot(t, data["rpm"], color="tab:blue", label="Motor speed (rpm)")
    (torque_line,) = ax_torque.plot(t, data["motor_torque"], color="tab:orange", label="Motor torque (Nm)")
    ax_torque.axhline(0, color="k", linewidth=0.5)
    ax_rpm.set_xlabel("Time (s)")
    ax_rpm.set_ylabel("Motor speed (rpm)", color="tab:blue")
    ax_torque.set_ylabel("Motor torque (Nm)", color="tab:orange")
    ax_rpm.tick_params(axis="y", colors="tab:blue")
    ax_torque.tick_params(axis="y", colors="tab:orange")
    ax_rpm.legend(handles=[rpm_line, torque_line], loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
    ax_rpm.grid(True, alpha=0.3)
    fig.tight_layout()

    # == Pack power over time ==
    fig, [ax1, ax2] = plt.subplots(nrows=2, ncols=1,figsize=(10, 4))
    ax1.plot(t, data["pack_power"] / 1000, color="b", linewidth=1)
    ax1.axhline(0, color="k", linewidth=0.5)
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("Pack power (kW)")
    ax1.set_title(f"Pack power over lap (net energy {data['energy_used'] / 3.6e6:.3f} kWh)")
    ax1.grid(True, alpha=0.3)

    ax3 = ax2.twinx()
    ax3.plot(t, data["voltage"], label="voltage", color="g", linestyle='--',linewidth=1)
    ax3.set_ylabel("Voltage (V)")

    ax2.plot(t, data["current"], label="current", color="b", linewidth=1)
    ax2.axhline(0, color="k", linewidth=0.5)

    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Current (A)")
    ax2.set_title(f"Pack power over lap (net energy {data['energy_used'] / 3.6e6:.3f} kWh)")
    ax2.grid(True, alpha=0.3)
    fig.tight_layout()

def visualize_on_track(data):
    # == Track Plots ==

    segments = np.stack([data["points"], np.roll(data["points"], -1, axis=0)], axis=1)

    # plots some time series onto racing line 
    def plot_along_track(values, label, title, cmap, norm):
        fig, ax = plt.subplots(figsize=(12, 8))
        ax.set_facecolor('black')
        ax.set_aspect("equal")
        ax.autoscale()
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        ax.set_title(title)
        ax.legend()
        ax.grid(True, alpha=0.3)

        lc = LineCollection(segments, cmap=cmap, norm=norm, linewidth=6)
        lc.set_array(0.5 * (values[:-1] + values[1:]))  # color each segment by its mean value
        ax.add_collection(lc)
        ax.plot(segments[0][0][0], segments[0][0][1], "ko", markersize=6, label="Start")

        fig.colorbar(lc, ax=ax, label=label)
        fig.tight_layout()

        return ax

    # speed
    ax_v = plot_along_track(data["v"], "Speed (m/s)", "Track colored by speed", "viridis", plt.Normalize(0, data["v"].max()))

    k_lim = np.abs(data["kappa"]).max()
    ax_k = plot_along_track(np.abs(data["kappa"]), "Curvature (1/m)", "Track colored by curvature", "viridis", plt.Normalize(0, k_lim))

    # longitudinal acceleration (green = accelerating, red = braking, centered on zero)
    a_lim = max(float(np.abs(data["a"]).max()), 1e-6)
    ax_a = plot_along_track(data["a"], "Longitudinal acceleration (m/s²)", "Track colored by longitudinal acceleration",
               "RdYlGn", plt.Normalize(-a_lim, a_lim))

    return ax_v, ax_a


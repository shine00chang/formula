import csv

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

from models import *
from track import sim_track 
from powertrain import sim_powertrain
from visualize import PSI0, visualize_on_track

# Reads a MoTeC CSV export and returns the two named columns.
# The file starts with a block of metadata, then a row of channel names (the first is "Time"),
# a row of units, and then the samples.
def read_motec_columns(path, columns):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header = next(i for i, row in enumerate(rows) if row and row[0] == "Time")
    names = rows[header]
    samples = np.array([[float(v) for v in row] for row in rows[header + 2:] if row and row[0] != ""])  # skip units row, blank rows
    out = [samples[:, names.index(col)] for col in columns]

    return out


if __name__ == "__main__":
    print("==Correlate Racing Line==")

    limit = LapLimits()
    limit.lat = 1.8 * 9.8
    limit.lon = 1.8 * 9.8
    limit.brake = 1.8 * 9.8
    limit.accel = 220 * mk12.drivetrain_eff * mk12.FDR / (mk12.mass * mk12.wheelR)
    limit.power = 70e3   # W
    limit.motor = 6000   # rpm
    limit.regen_torque_max = lambda rpm: np.ones(np.shape(rpm)) * -50

    lap_data = sim_track("2022 Endurance.csv", mk12, limit)
    lap_data = sim_powertrain(mk12, limit, lap_data)
    ax_v, ax_a = visualize_on_track(lap_data)

    # 1. Read datasets/mk12_MIS_tyler_racing_line.csv
    # 2. Extract x & y coordinates (z, x). Pick the first point as origin.
    # 3. Rotate each point by some angle PHI about origin
    # 4. Create segment collection connecting these points
    # 5. Plot it onto ax_v and ax_a

    # 1, 2. plot x = Z (negative), plot y = X, relative to the first point
    t, x, y = read_motec_columns("datasets/mk12_MIS_tyler_racing_line.csv",
                              ["Time", "Chassis World Pos Z Negative", "Chassis World Pos X"])
    x, y = x - x[0], y - y[0]
    y = -y

    # 3. rotate by PHI about the first point (the origin)
    # initial heading of the line, taken over its first 3 m (it is already curving after that)
    phi = np.radians(-167)
    print(f"rotating the racing line by {np.degrees(phi):.1f} deg")
    points = np.column_stack([x, y]) @ np.array([[np.cos(phi), np.sin(phi)], [-np.sin(phi), np.cos(phi)]])  # row vectors times R(phi)^T

    points += [-1, -10]

    # 4. segments between consecutive points
    segments = np.stack([points[:-1], points[1:]], axis=1)

    # 5. read lap data, grab torque and RPM to convert into acceleration and speed 
    t, rpm, torque = read_motec_columns("datasets/mk12_endurance_220nm_fullpush.csv",
                              ["Time", "Engine RPM", "Engine Torque"])
    a = torque * mk12.drivetrain_eff * mk12.FDR / (mk12.mass * mk12.wheelR)
    v = rpm * 2 * np.pi / 60 * mk12.wheelR / mk12.FDR


    # a collection can only belong to one axis, so make one for each
    lc = LineCollection(segments, cmap="RdYlGn", linewidth=1.5, linestyle="-", label="Tyler", zorder=4)
    lc.set_array(0.5 * (a[:-1] + a[1:]))  # color each segment by its mean value
    ax_a.add_collection(lc)
    ax_a.autoscale_view()
    ax_a.legend(loc="best")

    plt.show()

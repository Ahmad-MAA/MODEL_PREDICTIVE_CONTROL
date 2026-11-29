"""Draw the README's charts into ../charts/.

Runs main_mpc_car.main() itself, with no windows: each plt.show() in the script is
replaced by a step that keeps the plotted data. The charts are then redrawn from
that data, so they show exactly what the simulation produced. Run it from this folder:

    python make_charts.py
"""

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "charts"

# ---- Run the real simulation and keep what it plots -------------------------

_captured = {}


def _keep_plotted_data(*args, **kwargs):
    for num in plt.get_fignums():
        for ax in plt.figure(num).axes:
            for line in ax.get_lines():
                x = np.asarray(line.get_xdata(), dtype=float)
                if len(x) > 1:
                    _captured[line.get_label()] = (x, np.asarray(line.get_ydata(), dtype=float))
    plt.close("all")


os.environ["SAVE_ANIM"] = "0"
_show = plt.show
plt.show = _keep_plotted_data
import main_mpc_car  # noqa: E402  (imported after the backend is set)
import support_files_car  # noqa: E402

main_mpc_car.main()
plt.show = _show


def series(label):
    return _captured[label]


X_ref, Y_ref = series("Reference trajectory")
_, Y_car = series("Car position")
t, steer = series("steering [rad]")
_, yaw_ref = series("yaw_ref")
_, yaw = series("yaw")
_, v_ref = series("v_ref [m/s]")
_, v = series("v_actual [m/s]")
_, soc = series("SOC [-]")
_, p_kw = series("Power [kW]")

c = support_files_car.SupportFilesCar().constants
Ts = c["Ts"]
limit_deg = 30.0

# ---- Numbers quoted in the README --------------------------------------------

err = np.abs(Y_car - Y_ref)
half = len(t) // 2
within = next(i for i in range(len(t)) if np.all(err[i:] <= 0.5))
at_limit = np.abs(np.degrees(steer)) >= limit_deg - 1e-6
last_at_limit = t[np.where(at_limit)[0][-1]] if at_limit.any() else None
drive_wh = np.sum(np.clip(p_kw, 0, None)) * Ts / 3.6   # kW*s -> Wh
regen_wh = -np.sum(np.clip(p_kw, None, 0)) * Ts / 3.6
distance_m = np.sum(v[:-1]) * Ts

summary = {
    "start offset (m)": err[0],
    "within 0.5 m of the path from (s)": t[within],
    "x where it is within 0.5 m (m)": X_ref[within],
    "largest error, second half (m)": err[half:].max(),
    "steering at the 30 deg limit (% of time)": at_limit.mean() * 100,
    "last time at the limit (s)": last_at_limit,
    "final heading (rad)": yaw[-1],
    "peak speed (m/s)": v.max(),
    "time of peak speed (s)": t[np.argmax(v)],
    "final speed (m/s)": v[-1],
    "peak drive power (kW)": p_kw.max(),
    "peak regen power (kW)": -p_kw.min(),
    "energy drawn (Wh)": drive_wh,
    "energy recovered (Wh)": regen_wh,
    "net energy (Wh)": drive_wh - regen_wh,
    "final SOC (%)": soc[-1] * 100,
    "distance driven (m)": distance_m,
}

# ---- Style -------------------------------------------------------------------

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e4e3df"
REF = "#8a8984"     # references and limits: neutral, recessive
CAR = "#2a78d6"     # the simulated car: categorical slot 1
SOURCE = "Simulation: mpc_bev_sim/main_mpc_car.py (10 s, 0.02 s steps).  Charts: make_charts.py."

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.edgecolor": GRID,
    "axes.labelcolor": INK_2,
    "axes.linewidth": 0.8,
    "xtick.color": INK_2,
    "ytick.color": INK_2,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
})


def tidy(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)


def titles(fig, title, subtitle):
    fig.text(0.06, 0.955, title, fontsize=12.5, fontweight="bold", color=INK, va="top")
    fig.text(0.06, 0.905, subtitle, fontsize=9.5, color=INK_2, va="top")
    fig.text(0.06, 0.02, SOURCE, fontsize=8, color=INK_2)


def panel_title(ax, text):
    ax.set_title(text, loc="left", fontsize=9.5, color=INK)


def note(ax, xy, text, xytext=(8, 0), ha="left", va="center"):
    ax.annotate(text, xy, xytext=xytext, textcoords="offset points", ha=ha, va=va, fontsize=9, color=INK)


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / name, dpi=200)
    plt.close(fig)


# ---- 1. Path tracking ----------------------------------------------------------

fig, ax = plt.subplots(figsize=(8.8, 4.6))
fig.subplots_adjust(left=0.08, right=0.97, top=0.80, bottom=0.17)
titles(fig, "MPC steers the car onto the reference path",
       f"It starts {summary['start offset (m)']:.0f} m off the path and is within 0.5 m from "
       f"x = {summary['x where it is within 0.5 m (m)']:.0f} m ({summary['within 0.5 m of the path from (s)']:.1f} s)")
ax.plot(X_ref, Y_ref, color=REF, linewidth=2, label="Reference path")
ax.plot(X_ref, Y_car, color=CAR, linewidth=2, label="Car (MPC)")
ax.plot([X_ref[0]], [Y_car[0]], marker="o", markersize=6, color=CAR, markeredgecolor=SURFACE)
note(ax, (X_ref[0], Y_car[0]), "start", xytext=(6, 8))
ax.axvline(X_ref[within], color=GRID, linewidth=0.8)
note(ax, (X_ref[within], Y_ref.min() - 1), "within 0.5 m from here", xytext=(6, 0))
ax.set_xlabel("x along the reference path (m), which the script lays out at 20 m/s")
ax.set_ylabel("Sideways position, y (m)")
ax.set_ylim(Y_ref.min() - 4, max(Y_ref.max(), Y_car.max()) + 4)
ax.legend(loc="upper right", frameon=False, fontsize=8.5, labelcolor=INK)
tidy(ax)
save(fig, "path_tracking.png")

# ---- 2. Steering, sideways position and heading over time -------------------------

fig, (a1, a2, a3) = plt.subplots(3, 1, figsize=(8.8, 7.4), sharex=True)
fig.subplots_adjust(left=0.09, right=0.97, top=0.83, bottom=0.09, hspace=0.42)
titles(fig, "How the MPC steers: hard at first, then smaller, smooth corrections",
       f"Steering swings between its ±30° limits until {last_at_limit:.1f} s while it closes the gap, "
       "then follows the curves")

a1.plot(t, Y_ref, color=REF, linewidth=1.6, label="reference")
a1.plot(t, Y_car, color=CAR, linewidth=1.6, label="car")
panel_title(a1, "Sideways position, y (m)")
a1.legend(loc="upper right", frameon=False, fontsize=8.5, labelcolor=INK, ncol=2)

a2.plot(t, np.degrees(steer), color=CAR, linewidth=1.6)
for lim in (limit_deg, -limit_deg):
    a2.axhline(lim, color=REF, linewidth=0.8)
note(a2, (t[-1], limit_deg), "+30° limit", xytext=(-4, 7), ha="right")
note(a2, (t[-1], -limit_deg), "−30° limit", xytext=(-4, -9), ha="right")
a2.set_ylim(-40, 40)
panel_title(a2, "Steering angle (degrees)")

a3.plot(t, np.degrees(yaw_ref), color=REF, linewidth=1.6, label="reference")
a3.plot(t, np.degrees(yaw), color=CAR, linewidth=1.6, label="car")
panel_title(a3, "Heading (degrees)")
a3.legend(loc="lower left", frameon=False, fontsize=8.5, labelcolor=INK, ncol=2)
a3.set_xlabel("Time (s)")
for ax in (a1, a2, a3):
    tidy(ax)
save(fig, "steering_and_tracking.png")

# ---- 3. Speed ---------------------------------------------------------------------

fig, ax = plt.subplots(figsize=(8.8, 4.6))
fig.subplots_adjust(left=0.08, right=0.97, top=0.80, bottom=0.15)
titles(fig, "Speed control: it can't reach 15 m/s, and it slows down late",
       f"The PI controller asks for 15 m/s at 2 s; the car reaches {summary['peak speed (m/s)']:.1f} m/s "
       f"by {summary['time of peak speed (s)']:.1f} s, then ends at {v[-1]:.1f} m/s against a 10 m/s target")
ax.step(t, v_ref, where="post", color=REF, linewidth=1.6, label="target speed")
ax.plot(t, v, color=CAR, linewidth=2, label="car speed")
note(ax, (t[np.argmax(v)], v.max()), f"{v.max():.1f} m/s", xytext=(0, 9), ha="center", va="bottom")
note(ax, (t[-1], v[-1]), f"{v[-1]:.1f} m/s", xytext=(-4, 10), ha="right")
ax.set_ylim(0, 18)
ax.set_xlabel("Time (s)")
ax.set_ylabel("Speed (m/s)")
ax.legend(loc="lower right", frameon=False, fontsize=8.5, labelcolor=INK)
tidy(ax)
save(fig, "speed.png")

# ---- 4. Battery power and energy -------------------------------------------------------

used_wh = (soc[0] - soc) * c["battery_capacity"] / 3600.0
fig, (b1, b2) = plt.subplots(2, 1, figsize=(8.8, 6.2), sharex=True)
fig.subplots_adjust(left=0.09, right=0.97, top=0.81, bottom=0.10, hspace=0.38)
titles(fig, "The battery: drive power while speeding up, regeneration while slowing down",
       f"Net use over the 10 s: {summary['net energy (Wh)']:.1f} Wh of the 60 kWh pack "
       f"(state of charge {summary['final SOC (%)']:.2f}%)")
b1.plot(t, p_kw, color=CAR, linewidth=1.6)
b1.axhline(0, color=REF, linewidth=0.8)
b1.fill_between(t, p_kw, 0, where=p_kw < 0, color=CAR, alpha=0.15, linewidth=0)
note(b1, (t[np.argmax(p_kw)], p_kw.max()), f"{p_kw.max():.1f} kW drive", xytext=(-6, 6), ha="right", va="bottom")
k = np.argmin(p_kw)
note(b1, (t[k], p_kw[k]), f"{-p_kw[k]:.1f} kW regeneration (shaded)", xytext=(10, -2), va="top")
b1.set_ylim(-8, 24)
panel_title(b1, "Battery power (kW): positive = drawn, negative = recovered")

b2.plot(t, used_wh, color=CAR, linewidth=1.6)
note(b2, (t[-1], used_wh[-1]), f"{used_wh[-1]:.1f} Wh", xytext=(-4, 9), ha="right", va="bottom")
b2.set_ylim(0, max(used_wh) * 1.3)
panel_title(b2, "Energy taken from the battery so far (Wh)")
b2.set_xlabel("Time (s)")
for ax in (b1, b2):
    tidy(ax)
save(fig, "battery.png")

# ---- Print what was drawn ------------------------------------------------------------------

for key, value in summary.items():
    print(f"{key:42s} {value:.3f}" if value is not None else f"{key:42s} -")
print(f"Charts written to {OUT}")

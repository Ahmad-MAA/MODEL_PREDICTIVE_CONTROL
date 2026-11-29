"""Save the simulation's own result figures into ../charts/ for the README.

Runs main_mpc_car.main() with no windows. Each time the script calls plt.show(), the
figures it has drawn are saved as PNG files instead, exactly as the script draws them.
The numbers quoted in the README are printed at the end. Run it from this folder:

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

# Each result figure of main_mpc_car.py, recognised by its title (or first y-label), and its file name.
# The animation figure isn't saved: without a window its frames are never drawn.
FILES = {
    "Vehicle Path Tracking (MPC vs Reference)": "path_tracking.png",
    "δ [rad]": "steering_and_tracking.png",
    "Longitudinal Speed Tracking": "speed.png",
    "Battery SOC over Time": "soc.png",
    "Battery Power Profile": "power.png",
}

_saved = []
_data = {}


def _save_instead_of_show(*args, **kwargs):
    for num in plt.get_fignums():
        fig = plt.figure(num)
        for ax in fig.axes:
            for line in ax.get_lines():
                x = np.asarray(line.get_xdata(), dtype=float)
                if len(x) > 1:
                    _data[line.get_label()] = (x, np.asarray(line.get_ydata(), dtype=float))
        keys = [ax.get_title() for ax in fig.axes] + [ax.get_ylabel() for ax in fig.axes]
        name = next((FILES[k] for k in keys if k in FILES), None)
        if name:
            OUT.mkdir(exist_ok=True)
            fig.savefig(OUT / name, dpi=150, bbox_inches="tight")  # tight: keeps axis labels inside the image
            _saved.append(name)
    plt.close("all")


os.environ["SAVE_ANIM"] = "0"
_show = plt.show
plt.show = _save_instead_of_show
import main_mpc_car  # noqa: E402  (imported after the backend is set)

main_mpc_car.main()
plt.show = _show

# ---- Numbers quoted in the README, from the same run ---------------------------------

X_ref, Y_ref = _data["Reference trajectory"]
_, Y_car = _data["Car position"]
t, steer = _data["steering [rad]"]
_, yaw_ref = _data["yaw_ref"]
_, yaw = _data["yaw"]
_, v = _data["v_actual [m/s]"]
_, soc = _data["SOC [-]"]
_, p_kw = _data["Power [kW]"]
Ts = t[1] - t[0]

err = np.abs(Y_car - Y_ref)
half = len(t) // 2
within = next(i for i in range(len(t)) if np.all(err[i:] <= 0.5))
at_limit = np.abs(steer) >= np.pi / 6 - 1e-9
after = t >= 4.6  # once the steering has swung back from its last time at the limit (4.38 s)

summary = {
    "start offset (m)": err[0],
    "within 0.5 m of the path from (s)": t[within],
    "x where it is within 0.5 m (m)": X_ref[within],
    "largest error, second half (m)": err[half:].max(),
    "last time steering at the 0.52 rad (30 deg) limit (s)": t[np.where(at_limit)[0][-1]],
    "largest steering from 4.6 s (rad)": np.abs(steer[after]).max(),
    "heading, car and reference, at about 7.8 s (rad)": (yaw[np.argmin(np.abs(t - 7.8))], yaw_ref[np.argmin(np.abs(t - 7.8))]),
    "final heading (rad)": yaw[-1],
    "peak speed (m/s)": v.max(),
    "final speed (m/s)": v[-1],
    "peak drive power (kW)": p_kw.max(),
    "peak regen power (kW)": -p_kw.min(),
    "energy drawn (Wh)": np.sum(np.clip(p_kw, 0, None)) * Ts / 3.6,
    "energy recovered (Wh)": -np.sum(np.clip(p_kw, None, 0)) * Ts / 3.6,
    "final SOC (%)": soc[-1] * 100,
}
summary["net energy (Wh)"] = summary["energy drawn (Wh)"] - summary["energy recovered (Wh)"]

for key, value in summary.items():
    shown = " and ".join(f"{v:.3f}" for v in value) if isinstance(value, tuple) else f"{value:.3f}"
    print(f"{key:55s} {shown}")
print("Saved to", OUT, ":", ", ".join(_saved))

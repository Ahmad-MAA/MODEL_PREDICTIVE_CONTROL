# 🧠 MPC-BEV — Model Predictive Control for Path Tracking with Battery-Electric Vehicle Dynamics

A Python simulation of **Model Predictive Control (MPC)** for autonomous path tracking, extended with a simplified
**Battery Electric Vehicle (BEV)** model. It combines *lateral MPC steering control* with *longitudinal PI torque
control* and a *battery state-of-charge (SOC)* model.

> ✨ Developed and maintained by **Ahmad Abubakar Musa**
> 🧩 Adapted from original work by **Mark Misin Engineering**

> 📘 **New to control systems?** [EXPLAINED.md](EXPLAINED.md) explains the project in plain language: the idea, every
> term, the results, and answers to the questions people usually ask.

---

## 🚗 Overview

The simulation runs for 10 seconds in 0.02 s steps (501 steps). In that time:

- ⚙️ **Steering (MPC):** the car starts 10 m to the side of a curved reference path. At every step, the MPC looks
  0.4 s ahead (20 steps) and picks the steering change that best reduces the error in heading and sideways position.
- 🔋 **Speed (PI):** a PI controller sets the wheel torque to follow a target speed: 10 m/s, then 15 m/s from 2 s,
  then 10 m/s again from 6.5 s.
- ⚡ **Battery:** the wheel torque and speed give the electrical power: drawn while driving, recovered (regeneration)
  while braking. That power updates the state of charge of a 60 kWh battery.
- 🎥 **Output:** an animation of the car, then 5 result figures.

---

## 📈 Results

These are the result figures `main_mpc_car.py` itself draws, from one run with the settings in
`support_files_car.py`. `make_charts.py` saves them as images (see How to run, below). Angles are in radians, as in
the script: 0.52 rad is 30°.

### 1. Path tracking

![Vehicle Path Tracking (MPC vs Reference)](charts/path_tracking.png)

- The car (red, dashed) starts 10 m off the reference path (blue).
- The MPC steers it across, overshooting a little either side, and from **4.3 s** (x = 87 m on the chart) it stays
  **within 0.5 m** of the path.
- Over the second half of the run, its largest error is **0.19 m**.

### 2. Steering, heading and sideways position

![Steering angle, heading and sideways position over time](charts/steering_and_tracking.png)

- **Steering δ (top panel):** while closing the 10 m gap, the MPC asks for more than the ±0.52 rad (±30°) steering
  limit, so the steering swings from one limit to the other until **4.4 s**. From about 4.6 s it stays inside the
  limits and makes smaller, smooth corrections, up to about 0.34 rad (20°), as the path curves.
- **Heading ψ (middle panel):** the heading (red, dashed) follows the reference's shape (blue) but swings wider after
  5 s, for example −0.68 rad against −0.38 rad (−39° against −22°) at about 7.8 s. The path is laid out for a car at
  20 m/s, but this car drives at 10–13 m/s. A slower car has to point further across the road to keep up sideways (see
  Limitations).
- **Sideways position Y (bottom panel):** the car crosses the reference twice while closing in, then sits on it.

### 3. Speed

![Longitudinal Speed Tracking](charts/speed.png)

- **Speeding up (2 s to 6.5 s):** the PI controller asks for full torque at once. The torque limit (400 Nm at the
  wheels) allows only about 0.7 m/s², so the car reaches **13.0 m/s**, not 15 m/s, by the time the target drops.
- **Slowing down (from 6.5 s):** the controller's integral term built up a lot of error while the torque was at its
  limit. It keeps the torque only a little below zero, so the car slows gently and ends at **11.6 m/s** against a
  10 m/s target.

### 4. Battery

![Battery Power Profile](charts/power.png)

- **Power:** at 2 s the torque jumps to its limit and the power jumps to about 14 kW. At constant torque, power grows
  with speed, up to **18.8 kW** at 6.5 s. When the target speed drops, the torque turns negative, the power goes
  below zero, and the motor recovers up to **3.7 kW**.

![Battery SOC over Time](charts/soc.png)

- **State of charge** (1 = full): it falls while the car speeds up, to about 0.99965 at 6.5 s. Then it rises a little
  as regeneration puts energy back.
- Over the run the car draws 21.3 Wh and recovers 3.2 Wh. That's a net **18.1 Wh** of the 60 kWh pack, so the state
  of charge ends at **99.97%**.

---

## 🔋 BEV & control model

**Longitudinal dynamics** (aerodynamic drag and rolling resistance):

```math
m\,\dot{v}_x = \frac{T_w}{R_w} - \tfrac{1}{2}\rho\,C_d\,A\,v_x^2 - m\,g\,C_{rr}
```

**Power flow.** One efficiency, η = 0.92, is used for both driving and regeneration:

```math
P_{mech} = \frac{T_w\,v_x}{R_w},\qquad
P_{elec} = \begin{cases} P_{mech}/\eta, & P_{mech} \ge 0 \\ P_{mech}\,\eta, & P_{mech} < 0 \end{cases}
```

**Battery SOC:**

```math
SOC_{k+1} = SOC_k - \frac{P_{elec}\,T_s}{E_{batt}}
```

**Speed control (PI):** the wheel torque, limited to ±400 Nm:

```math
T_w = K_p\,e_v + K_i \int e_v\,dt,\qquad e_v = v_{ref} - v_x
```

**Lateral dynamics:** a single-track (bicycle) model with states lateral velocity, heading, yaw rate and sideways
position. Its matrices depend on the speed. They are discretised with Euler's method every step:

```math
x = [\,\dot{y},\ \psi,\ \dot{\psi},\ Y\,]^T,\qquad x_{k+1} = (I + T_s A(v_x))\,x_k + T_s B\,\delta_k
```

**MPC:** each step, the controller minimises the error in heading and sideways position over the next 20 steps, plus
a penalty on steering changes:

```math
J = \sum_{i=1}^{19} e_i^T Q\, e_i + e_{20}^T S\, e_{20} + \sum_{i=0}^{19} \Delta\delta_i^T R\, \Delta\delta_i,
\qquad e = \begin{bmatrix}\psi_{ref} - \psi \\ Y_{ref} - Y\end{bmatrix}
```

The problem has no constraints, so its solution is direct: Δδ = −H⁻¹F. Only the first steering change is applied, and
the steering is then clipped to ±30°.

### Parameters (`support_files_car.py`)

| Vehicle | | Battery & powertrain | | Control | |
|---|---|---|---|---|---|
| Mass | 1500 kg | Battery | 60 kWh | MPC horizon | 20 steps (0.4 s) |
| Yaw inertia | 3000 kg·m² | Efficiency η | 0.92 | Q, S | identity |
| Front / rear cornering stiffness | 19,000 / 33,000 N/rad | Wheel radius | 0.3 m | R | 1 |
| CG to front / rear axle | 2.0 / 3.0 m | Max wheel torque | 400 Nm | Steering limit | ±30° |
| Drag coefficient, frontal area | 0.32, 2.2 m² | Rolling resistance | 0.015 | PI gains Kp, Ki | 250, 40 |

---

## ⚠️ Limitations

- **The MPC's prediction matrices are built at the starting speed (10 m/s).** They are rebuilt only in the last 0.4 s,
  when the horizon shrinks. The lateral model is re-linearised at the current speed every step, but the optimiser
  doesn't use it in between.
- **The reference path is laid out for 20 m/s** (x = 20·t, 200 m in 10 s), but the car drives at 10–13 m/s (114 m).
  The script places the car at the path's x for each moment, and the MPC matches heading and sideways position over
  time. So y matches, but the heading runs larger than its reference.
- **The optimiser doesn't know the steering limit.** The ±30° clip is applied after it, so the steering swings
  between the limits while the car closes the starting gap.
- **The torque is limited at the wheels with no gearbox**, which caps acceleration at about 0.7 m/s².
- **The PI speed controller has no anti-windup**, so the car slows late after the target drops.
- **Simple battery model:** energy only (no voltage, current, temperature or motor map), with one efficiency for
  driving and regeneration.
- Educational simulator: a simplified single-track model, not for real-time control.

---

## 🧩 File structure

```
MODEL_PREDICTIVE_CONTROL/
├── README.md
├── EXPLAINED.md               # the project in plain language
├── charts/                    # the simulation's result figures, used in this README
└── mpc_bev_sim/
    ├── main_mpc_car.py        # runs the simulation, the animation and 5 result figures
    ├── support_files_car.py   # parameters, vehicle and battery models, MPC matrices
    ├── make_charts.py         # saves main_mpc_car.py's result figures into charts/
    ├── __init__.py            # package metadata; exports SupportFilesCar
    ├── requirements.txt
    ├── pyproject.toml
    └── LICENSE
```

---

## ⚙️ How to run

You need Python 3.8 or newer. NumPy and Matplotlib are installed with it.

### Option 1: install it, then run the `mpc-bev-demo` command

```bash
git clone https://github.com/Ahmad-MAA/MODEL_PREDICTIVE_CONTROL.git
cd MODEL_PREDICTIVE_CONTROL/mpc_bev_sim
pip install -e .
mpc-bev-demo
```

`pip install -e .` needs pip 21.3 or newer. It installs NumPy and Matplotlib and adds the `mpc-bev-demo` command, which
then works from any folder. You can also use the package in your own code:
`from mpc_bev_sim import SupportFilesCar`.

### Option 2: run the script directly

```bash
cd MODEL_PREDICTIVE_CONTROL/mpc_bev_sim
pip install -r requirements.txt
python main_mpc_car.py
```

Run it from the `mpc_bev_sim` folder, because the script finds `support_files_car.py` there.

### What you'll see

- It prints the final speed and state of charge.
- It opens the animation: the car on the road, a close-up of its wheels, and steering, heading and sideways position
  as they happen.
- When you close the animation window, 5 figures open one at a time: path tracking; steering, heading and sideways
  position; speed; state of charge; battery power.

**To save the animation as MP4** (needs `ffmpeg`, or `pip install imageio-ffmpeg`):

```bash
SAVE_ANIM=1 MPLBACKEND=Agg mpc-bev-demo                                   # macOS / Linux
$env:SAVE_ANIM="1"; $env:MPLBACKEND="Agg"; mpc-bev-demo                   # Windows PowerShell
```

This writes `mpc_bev_demo.mp4` into the folder you run it from. Use `python main_mpc_car.py` in place of
`mpc-bev-demo` if you didn't install it.

**To remake the charts in this README:** run `python make_charts.py` from `mpc_bev_sim`. It runs `main_mpc_car.py`
without opening any windows, saves its 5 result figures into `charts/` exactly as the script draws them, and prints
the numbers quoted above.

---

## 🪪 License & attribution

This project is released under the MIT License with an added attribution clause (see
[`mpc_bev_sim/LICENSE`](mpc_bev_sim/LICENSE)).

**Adaptations & BEV extensions** — © 2025 Ahmad Abubakar Musa
**Original control structure & concepts** — © Mark Misin Engineering

If you reuse or extend this work, please keep both names in headers or citations.

---

### ✉️ Author

**Ahmad Abubakar Musa**
Renewable Energy & Control Systems Engineer
📍 Glasgow, United Kingdom
🐙 [github.com/Ahmad-MAA](https://github.com/Ahmad-MAA)

---

Enjoy exploring the synergy between **control systems**, **vehicle dynamics** and **energy management** ⚡🚘

# This project, explained simply

A plain-language guide to **MPC-BEV**: what it is, the ideas behind it, the problem it solves, where it is used, what
it found, and how to answer questions about it. No background in control engineering is needed. The technical version
is in the [README](README.md).

---

## 1. The 5-year-old version

Think about riding a bike along a wiggly path.

- You don't just look at your front wheel. You **look a little way ahead**, see the path bend, and **plan** how to turn
  the handlebars.
- You only do the **first bit** of that plan. A moment later you look again and make a new plan.
- You don't yank the handlebars. You turn them **smoothly**, just enough to stay on the path.

This project teaches a pretend **electric car** to steer like that. It looks ahead, plans, does the first bit, and
plans again, 50 times every second.

The car also has a **battery**, like a big phone battery:

- pressing the accelerator **uses up** battery;
- slowing down can **put a little back**, like a bicycle dynamo that makes electricity when the wheel turns.

So the project answers two questions: **can the car stay on the path?** and **how much battery does it use?**

---

## 2. Words you need, explained

| Word | What it means in everyday language |
|---|---|
| **BEV (Battery Electric Vehicle)** | A car that runs only on a battery and electric motor. No petrol engine. |
| **Simulation** | A pretend version of the real thing, made of maths, that runs on a computer. Nothing real moves. |
| **Controller** | The "brain" that decides what to do: how much to steer, how hard to accelerate. |
| **MPC (Model Predictive Control)** | A controller that uses a **model** (a maths copy of the car) to **predict** the next moments, then picks the best actions. It does only the first action, then repeats. The bike rider above is doing MPC. |
| **Model** | Equations that say how the car moves when you steer or press the pedal. |
| **Prediction horizon** | How far ahead the controller looks. Here: 20 steps of 0.02 s = **0.4 seconds**, which is 4 to 5 metres at these speeds. |
| **Time step** | How often the computer updates everything. Here: every **0.02 s**, that is 50 times a second. |
| **Cost (or cost function)** | A score for a plan: points lost for being off the path, and for big steering movements. The MPC picks the plan with the lowest score. |
| **Weights (Q, R)** | How much each kind of mistake matters in the score. Q is for being off the path, R is for steering a lot. |
| **Reference path** | The line the car is supposed to follow. |
| **Sideways position (lateral position, Y)** | How far left or right the car is. |
| **Heading (yaw)** | Which way the car's nose is pointing. |
| **Steering angle** | How far the front wheels are turned. Here it is limited to ±30°. |
| **Saturation / limit** | When the controller wants more than is possible (more than 30° of steering), it gets only the maximum. |
| **Bicycle model** | A simple car model that treats the two front wheels as one wheel and the two back wheels as one, like a bicycle. It is a standard simplification. |
| **PI controller** | A simpler controller, used here for speed. **P** (proportional) pushes harder the further you are from the target speed. **I** (integral) remembers how long you have been off target, and adds more push over time. |
| **Windup** | When the I part keeps "remembering" error while the motor is already at maximum, it builds up too much. Later it over-pushes. That is like still pedalling hard after you've reached the top of the hill. |
| **Anti-windup** | A fix that stops the I part building up while the motor is maxed out. This project doesn't have one yet. |
| **Torque** | Turning force, here at the wheels. More torque means faster acceleration. |
| **Drag (aerodynamic)** | Air pushing against the car. It grows quickly with speed. |
| **Rolling resistance** | The tyres' small, steady resistance to rolling. |
| **Regenerative braking ("regen")** | Slowing down by running the motor backwards as a generator. That puts energy back into the battery. |
| **Efficiency (η = 0.92)** | 92% of the energy gets through; 8% is lost as heat in the motor and electronics. |
| **Power (kW)** | How fast energy is used at a moment, like how fast water flows from a tap. A kettle is about 3 kW. |
| **Energy (Wh, kWh)** | How much was used in total, like how much water filled the bucket. The battery holds 60 kWh. |
| **SOC (state of charge)** | The battery's fuel gauge: 100% is full. |

---

## 3. The problem this project tackles

**The question:** how can a car steer itself along a curvy road **smoothly and accurately**, while also controlling
its speed and keeping track of battery energy?

**Why it is hard:**

- The car can't change direction instantly: it has weight and momentum.
- Steering has limits: wheels can only turn so far.
- Being accurate and being smooth pull against each other. Steer too gently and you drift off the path. Steer too
  hard and the ride is jerky, or unstable.
- For an electric car, every acceleration costs battery, and every slow-down is a chance to recover some.

**Why MPC suits it:** MPC looks ahead, so it starts turning *before* the bend, not after. It weighs accuracy against
smooth steering in one score, and it re-plans constantly, so it corrects for anything unexpected.

---

## 4. How the simulation works, step by step

The simulation runs for **10 seconds**. Every 0.02 s (500 times in total) it does this loop:

1. **Look:** where is the car now (sideways position, heading, speed), and where should it be?
2. **Predict and plan (MPC):** using the car model, try out steering plans for the next 0.4 s and score each one. Keep
   the plan with the best score.
3. **Act:** do only the **first** steering move of that plan, kept within ±30°.
4. **Speed (PI):** compare the speed with its target (10 m/s, then 15 m/s from 2 s, then 10 m/s from 6.5 s), and set
   the wheel torque, up to a 400 Nm limit.
5. **Physics:** work out how the car moves: the torque pushes it forward, while drag and tyre resistance hold it back.
6. **Battery:** work out the electrical power (positive when driving, negative when recovering), and take it off, or
   add it back to, the 60 kWh battery.
7. **Repeat.**

To make it a real test, the car **starts 10 metres to the side of the path**, about three motorway lanes away.

**For scale:** 10 m/s is 36 km/h (22 mph), and 15 m/s is 54 km/h (34 mph).

---

## 5. What it found

These are the figures the simulation itself prints. Angles are in **radians**, an engineering unit for angles:
0.52 rad is 30°, and 0.34 rad is about 20°.

### Staying on the path

![Path tracking](charts/path_tracking.png)

- **Blue** is the path to follow, and **red dashed** is the car.
- The car starts 10 m off the path. The MPC steers it across, overshooting a little either way, and from **4.3
  seconds** it stays **within 0.5 m** of the path.
- In the second half of the run, its biggest miss is **0.19 m**: 19 cm, less than the length of a school ruler.

### How it steers

![Steering](charts/steering_and_tracking.png)

The three panels show, from top to bottom: steering angle **δ**, heading **ψ**, and sideways position **Y**.

- **First 4.4 seconds (top panel):** it is far off the path, so it asks for more steering than the 30° (0.52 rad) limit
  allows. The steering swings from one limit to the other, like a learner driver yanking the wheel to get back into
  lane.
- **From about 4.6 seconds:** small, smooth corrections, up to about 0.34 rad (20°), as the road curves.
- **Heading (middle panel):** it follows the reference's shape but turns further. The path was drawn for a car going
  20 m/s, but this one goes 10 to 13 m/s. A slower car has to point more sideways to keep up with the path's
  left-right movement.
- **Sideways position (bottom panel):** the red dashed line lands on the blue one and stays there.

### Speed

![Speed](charts/speed.png)

- At 2 s the target jumps to 15 m/s. The motor gives its maximum torque at once, but that only allows about **0.7 m/s²**
  of acceleration. (At that rate, 0 to 100 km/h would take about 39 seconds. A real electric car is much quicker.) So
  the car reaches only **13.0 m/s** (47 km/h) by the time the target drops back.
- When the target drops to 10 m/s at 6.5 s, the car slows only gently. The PI controller's "memory" (the I part) built
  up while the motor was maxed out, and it still says "push forward" (windup). The car ends at **11.6 m/s**, not 10.

### Battery

![Battery power](charts/power.png)

- **Peak drive power: 18.8 kW** (about 25 horsepower, or six kettles), just before the target speed drops.
- **Peak regeneration: 3.7 kW,** where the line goes below zero. That is energy flowing *back* into the battery while
  slowing down.

![Battery state of charge](charts/soc.png)

- **The fuel gauge** (1 = full) drops while the car speeds up. Then it climbs back a little as regeneration puts
  energy back.
- **Energy:** 21.3 Wh used and 3.2 Wh recovered, so **18.1 Wh** net. That would run a 10 W LED bulb for about 1.8
  hours. It is 0.03% of the 60 kWh battery, so the gauge reads **99.97%** (0.9997 on the chart).

### The results in one table

| What | Result | In everyday terms |
|---|---|---|
| Starting gap | 10 m | about three lanes |
| Back within 0.5 m of the path | after 4.3 s | |
| Biggest miss, second half | 0.19 m | under a ruler's length |
| Steering at its limit | until 4.4 s | getting back into lane |
| Top speed reached | 13.0 m/s | 47 km/h; the target was 54 km/h |
| Final speed | 11.6 m/s | 42 km/h; the target was 36 km/h |
| Peak drive power | 18.8 kW | about 25 hp |
| Peak regeneration | 3.7 kW | a bit more than a kettle, flowing back in |
| Net energy | 18.1 Wh | a 10 W LED for 1.8 hours |
| Battery left | 99.97% | |

---

## 6. Where this is used in the real world

- **Lane-keeping assist and self-driving cars:** MPC is a common way to steer automated vehicles along a planned path.
- **Electric vehicle energy management:** planning speed and braking to use less battery and recover more by
  regeneration ("eco-driving").
- **Robots and drones:** following paths and avoiding obstacles while respecting motor limits.
- **Industry:** MPC has long been used to run chemical plants and refineries, wherever you must plan ahead under
  limits.
- **Teaching:** a compact, readable example of MPC, a vehicle model and a battery model working together.

---

## 7. How we know the results are right

- **A real bug was found and fixed.** In the original version, one minus sign in the MPC's maths was wrong. The
  steering sat at its limit 99.8% of the time, the car drove in circles, and it ended up 34 m off the path. Running the
  simulation and plotting it showed the problem. Fixing that one sign made the car follow the path. **The lesson:
  always run the code and look at the results, don't just read it.**
- **Every number in the README and in this guide comes from running the simulation.** `make_charts.py` runs the real
  simulation and prints the figures. The same numbers came out on two different Python set-ups.
- **The install works:** `pip install -e .` and the `mpc-bev-demo` command were tested on a real Windows PC.

---

## 8. What the simulation does **not** do (be honest about this)

- **The MPC's internal maths is set up for 10 m/s** and isn't refreshed as the speed changes, except in the last 0.4 s.
- **The path is drawn for 20 m/s**, but the car drives at 10 to 13 m/s. Sideways position still matches; heading
  doesn't.
- **The MPC doesn't know about the 30° steering limit.** The limit is applied afterwards. A constrained MPC would plan
  within it.
- **No gearbox:** 400 Nm at the wheels gives gentle acceleration.
- **No anti-windup** in the speed controller, so it slows down late.
- **A simple battery:** energy only. There is no voltage, current, temperature or motor-efficiency map, and one
  efficiency is used both ways.
- **Simplified physics:** a bicycle model on flat ground, with no tyre slip limits, wind or hills. It is a teaching
  simulator, not real-car software.

---

## 9. Defending the project: likely questions, and good answers

**"In one sentence, what does your project do?"**
> It simulates an electric car that steers itself with Model Predictive Control, controls its speed with a PI
> controller, and tracks its battery energy, including energy recovered when slowing down.

**"What is MPC, simply?"**
> A controller that uses a model of the car to look a short time ahead, scores possible steering plans by how
> accurate and how smooth they are, applies only the first step of the best plan, and then repeats. Here it looks 0.4
> s ahead and re-plans 50 times a second.

**"Why use MPC instead of a simpler controller like PID?"**
> MPC plans ahead, so it starts turning before a bend, not after it. It also balances several goals in one score
> (stay on the path, keep heading right, steer smoothly) and can be extended to respect limits directly. A PID only
> reacts to the error it sees now. For speed, where the job is simple, I did use a PI controller.

**"Why does the steering hit its limit at the start?"**
> The car starts 10 m off the path on purpose, as a hard test. Closing that gap quickly needs more than 30° of
> steering, so it saturates for the first 4.4 s. Once it is close, it steers smoothly. A constrained MPC, which plans
> within the limit, would make the start smoother. That is an improvement I'd make.

**"Why doesn't the car reach 15 m/s?"**
> The torque limit is applied at the wheels with no gearbox, which allows only about 0.7 m/s². In 4.5 seconds that adds
> about 3 m/s, so it reaches 13 m/s. A gear ratio, as in real electric cars, would fix it.

**"Why does it end at 11.6 m/s and not 10?"**
> Windup. While the motor was at full torque, the PI controller's integral kept growing. When the target dropped, that
> stored-up value still pushed forward, so the car only braked gently. Anti-windup, which pauses the integral while the
> motor is maxed out, would fix it.

**"Why doesn't the heading match the reference?"**
> The reference path was laid out for a car at 20 m/s, but this car drives at 10 to 13 m/s. To keep up with the path's
> sideways movement at a lower speed, it has to point further across. Sideways position, which is what keeps it in its
> lane, matches to within 19 cm.

**"Is 18 Wh a realistic amount of energy?"**
> For this short run, yes, it is a sensible order of size. It works out at about 159 Wh per kilometre, in the range
> often quoted for real electric cars. But this run is mostly acceleration, so it isn't a fair efficiency figure.

**"What does the BEV part add to a standard MPC demo?"**
> It adds the speed dynamics (torque, drag, rolling resistance), a torque limit, a speed controller and a battery
> model with regeneration. So it shows not just "does it steer well" but also "what does it cost in energy".

**"What is your work and what came from elsewhere?"**
> The lateral MPC structure is adapted from Mark Misin Engineering's teaching material, which is credited in the
> code and README. The BEV extension is mine: speed dynamics, the battery and regeneration, the speed controller, and
> re-linearising the model at the current speed.

**"Did you have any help?"**
> Answer this honestly, in your own words. For example: I used an AI coding assistant (Claude Code) to run and check
> the simulation. It found and fixed the sign bug, fixed the packaging so `pip install -e .` works, drew the charts and
> wrote these explanations. I reviewed and merged each change and ran the install myself.

**"How do you know it works?"**
> It was run and the outputs were checked, not just the code. That is how the sign bug was found: the steering was
> stuck at its limit and the car drove in circles. After the fix, the car stays within 0.19 m of the path, and the
> same numbers come out on two different Python set-ups.

**"What would you improve next?"**
> 1. Refresh the MPC's maths at the current speed every step.
> 2. Add the steering limit inside the MPC (a constrained MPC, solved as a quadratic program).
> 3. Add anti-windup to the speed controller.
> 4. Add a gear ratio and a motor efficiency map.
> 5. Lay the path out at the car's real speed.
> 6. Test on more paths, speeds and starting gaps.

---

## 10. The whole project in one paragraph

This project simulates a self-steering electric car. Every 0.02 s, a Model Predictive Controller uses a simple
"bicycle" model of the car to look 0.4 s ahead, picks the smoothest accurate steering plan, and applies its first step.
A PI controller sets the motor torque to follow a target speed, and a battery model tracks the energy used, and the
energy recovered when slowing down. Starting 10 m off a curvy path, the car is back within 0.5 m after 4.3 s and
stays within 0.19 m after that. It reaches 13 m/s against a 15 m/s target (limited by torque), and uses a net 18.1 Wh
of its 60 kWh battery in 10 s, with up to 3.7 kW recovered by regeneration. Along the way, running the code exposed a
one-character sign bug that had made the car drive in circles. Fixing it is what made the results above possible.

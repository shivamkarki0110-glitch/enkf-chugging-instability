# Learning a combustion time-lag with an Ensemble Kalman Filter

An Ensemble Kalman Filter, written from scratch in plain Python, that corrects a chugging model with noisy sensor data and learns its time lag τ.

---

## Why I built this

In my M.Tech thesis I studied chugging, a low-frequency combustion instability
in liquid rocket engines, in Heidmann's LOX/GH2 combustor using CFD and
reduced-order models. My original aim was to build an ANN model, but as the
project went on we realised we did not have enough data to train and test it,
so we had to drop the idea.

Recently, I came across data assimilation. My first thought was simple: if
the main problem in rocket engines is the lack of data, maybe data assimilation
could produce physically consistent data to train an ML model. As I read more
(Evensen; Nóvoa & Magri), I realised its main purpose is something more useful:
combining a model with live, noisy sensor readings to correct the state of the
system, and learn its unknown parameters, while it is running.

This matters for combustors because reduced-order models contain parameters,
such as the combustion time lag τ, that we never know exactly, and a wrong value
can make the model useless. So I wrote a stochastic EnKF from scratch in plain
Python, to understand every step, and tested whether it can track chugging and
learn τ from noisy pressure readings alone.

*I built this while learning data assimilation, with step-by-step guidance
from an AI tutor (Claude). I wrote and ran the code myself, piece by piece.*

---

## The model

A time-lag model of chugging, from my thesis work
(time in units of the gas residence time θ_g):

```
dφ/dt = −φ  −  P·φ(t − τ)  −  κ·φ³
        ───     ─────────     ────
       nozzle   injector,     saturation
                DELAYED
```

| Symbol | Meaning | Value |
|---|---|---|
| φ | chamber-pressure fluctuation / mean Pc | — |
| P | injector "softness", Pc / (2 ΔP_LOX) (Summerfield) | 1.13 (stable), 5.56 (chug) |
| τ | combustion time lag | 2.0 θ_g (**true value**) |
| κ | saturation strength (my addition, limits the amplitude) | 60 |
| dt | time step (explicit Euler) | 0.001 θ_g |

With the thesis operating points, the model reproduces the right behaviour:

| Operating point | P | Result | Thesis |
|---|---|---|---|
| ΔP_LOX = 0.68 MPa | 1.13 | dies out (~1.6e-08) → stable | stable |
| ΔP_LOX = 0.108 MPa | 5.56 | limit cycle, amplitude **0.276**, period ~4.4 θ_g | chugs, amplitude **0.27** |

---

## The experiment (twin experiment)

One run of the model (P = 5.56, τ = 2.0) plays the **real engine**.
The filter never sees it directly, only noisy readings of it.

| Item | Setting |
|---|---|
| Truth | model run from φ = 0.01, 120 θ_g |
| Sensor | every 0.5 θ_g (~9 readings per chug cycle), Gaussian noise σ = 0.02 → 240 readings |
| Ensemble | N = 20 members, starting φ ~ N(0.01, 0.005) |
| Filter | stochastic EnKF (perturbed observations), K = B / (B + R) |
| Score | mean absolute error vs truth over the last 100 readings |

---

## Stages and results

| Stage | What it does | Filter error | vs sensor (0.017) |
|---|---|---|---|
| 1 | Forward model: stable vs chug point | — | — |
| 2 | Noisy sensor readings of the truth | — | — |
| 3 | Ensemble, **no** correction: spread grows 0.006 → 0.12, members drift out of phase | — | — |
| 4 | EnKF, **correct** τ = 2.0 | **0.0007** | **24× better** |
| 5 | EnKF, **wrong** τ = 1.6 | **0.236** | **14× worse** |
| 6 | EnKF **learns τ** (state augmentation), starting from τ ≈ 1.6 | **0.0020** | **8.6× better** |

**Stage 6: how the learned τ moved** (true value 2.0)

| Reading | 0 | 10 | 20 | 50 | 100 | 239 |
|---|---|---|---|---|---|---|
| mean τ | 1.571 | 1.783 | 1.875 | 1.994 | 1.995 | **2.0008** |

<!-- 📈 LATER: put the figure here, e.g.  ![tau convergence](figures/tau.png) -->

---

## What I learned

- **The EnKF.** The ensemble spread tells the filter how unsure the model is,
  and K = B / (B + R) balances model and sensor. Together they beat either
  one alone (24× better than the sensor).
- **The twin experiment.** With a model run as the "real engine", the truth
  is known, so I can measure exactly how well the filter works.
- **Test with a wrong model too.** The correct τ made the filter look
  perfect. Only a wrong τ showed me how it can fail.
- **Model bias.** With a wrong τ the members drift together, the spread
  collapses, K goes to ~0 and the sensor is ignored: wrong but confident,
  14× worse than the sensor (the bias problem described by Dee).
- **Fix the physics, not just the output.** Each member carries its own τ,
  corrected through its covariance with pressure, even though τ is never
  measured. Only τ changes (1.57 → 2.0008); the model stays the same.

---

## How to run

Plain Python 3.9+, no external packages (only `random` and `statistics`).

```bash
python chug.py
```

Takes about 3 seconds. Random seeds are fixed, so the numbers above are reproduced exactly.
The code is split into commented `STAGE 1` … `STAGE 6` blocks.

---

## Limitations

- **Twin experiment only.** The "real engine" is my own model, so the model
  and the truth have exactly the same physics. Real data will be harder.
- **Assumed values.** θ_g = 1.5 ms and τ = 2 θ_g are assumed, not measured.
- **A simple test case.** One pressure value, one unknown parameter (τ),
  simple Euler time stepping.
- **No inflation.** By the end the τ spread is ~0.0004, so the filter is very
  sure of itself. If τ changed during the run, it would be too confident to
  follow it.

---

## References

1. Evensen, G., 2003. The ensemble Kalman filter: Theoretical formulation and practical implementation. *Ocean Dynamics*, 53(4), pp. 343–367.
2. Dee, D.P., 2005. Bias and data assimilation. *Quarterly Journal of the Royal Meteorological Society*, 131(613), pp. 3323–3343.
3. Nóvoa, A. and Magri, L., 2022. Real-time thermoacoustic data assimilation. *Journal of Fluid Mechanics*, 948, A35.
4. Nóvoa, A., Racca, A. and Magri, L., 2024. Inferring unknown unknowns: Regularized bias-aware ensemble Kalman filter. *Computer Methods in Applied Mechanics and Engineering*, 418, 116502.
5. Summerfield, M., 1951. A theory of unstable combustion in liquid propellant rocket systems. *Journal of the American Rocket Society*, 21(5), pp. 108–114.
6. Heidmann, M.F., 1967. *Study of chugging instability with liquid-oxygen and gaseous-hydrogen combustors.* NASA.
7. Heidmann, M.F., 1965. *Oscillatory combustion of a liquid-oxygen jet with gaseous hydrogen.* NASA TN D-2753.
8. Heidmann, M.F., 1965. *Oxygen-jet behavior during combustion instability in a two-dimensional combustor.* NASA TN D-2725.

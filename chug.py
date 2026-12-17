# =====================================================================
# chug.py  -  Ensemble Kalman Filter (EnKF) on a chugging model
#
# I built this step by step to learn data assimilation on a problem I
# know well: CHUGGING (low-frequency combustion instability) in
# Heidmann's LOX/GH2 combustor, which I studied in my M.Tech thesis.
#
# The project is a "twin experiment": one run of my model plays the
# role of the REAL engine (the truth). I take noisy "sensor readings"
# from it, then check whether an EnKF can track the truth using only
# those readings.
#
#   Stage 1 - Forward model: the chugging equation, stable vs chug point
#   Stage 2 - Sensor: noisy pressure readings taken from the truth
#   Stage 3 - Ensemble: 20 model runs from slightly different starts
#             (without correction they drift out of phase)
#   Stage 4 - EnKF: correct the ensemble at every reading
#             -> filter error ~24x smaller than the sensor's
#   Stage 5 - Wrong model: give the ensemble a wrong time lag (tau)
#             -> the filter becomes ~14x WORSE than the sensor
#   Stage 6 - Learn tau: each member carries its own tau guess and the
#             EnKF corrects it too (state augmentation)
#             -> tau goes from ~1.57 to ~2.00 by itself, and the filter
#                is ~8.6x better than the sensor again
#
# ---------------------------------------------------------------------
# The model (time measured in units of gas residence time theta_g):
#
#     d(phi)/dt = -phi  -  P * phi(t - tau)  -  kappa * phi^3
#                 ----     ----------------     --------------
#                nozzle    injector, DELAYED     saturation
#
#   phi   = chamber-pressure fluctuation as a fraction of mean Pc
#           (phi = 0.01 means pressure is 1% above normal)
#   -phi  = NOZZLE: extra pressure escapes through the nozzle -> calms it
#   P     = injector "softness" = Pc / (2 * dP_LOX)   (Summerfield)
#           high Pc -> smaller injector dP -> less LOX flows in ->
#           that LOX burns tau later -> less gas then. This delayed
#           push is what DRIVES chugging.
#   tau   = combustion time lag (atomise + vaporise + burn)
#   kappa = my added saturation term: tiny when phi is small, pushes
#           back hard when phi is big, so the chug levels off.
#
# Thesis operating points:
#   Stable point : dP_LOX = 0.68 MPa,  Pc = 1.532 MPa  -> P = 1.13
#   Chug point   : dP_LOX = 0.108 MPa, Pc = 1.203 MPa  -> P = 5.56
#                  (thesis measured chug amplitude dPc/Pc = 0.27)
#
# Model results: P = 1.13 dies out (~1.6e-08)  -> stable, like Heidmann
#                P = 5.56 levels off at ~0.276 -> chugs, thesis says 0.27
#                Chug period ~4.4 theta_g -> ~151 Hz if theta_g = 1.5 ms
#                (theta_g = 1.5 ms and tau = 2 theta_g are ASSUMED values)
# =====================================================================

import random
import statistics


# =====================================================================
# FUNCTIONS
# =====================================================================

# ---------------------------------------------------------------------
# Stage 1: run the chugging model from the start
# ---------------------------------------------------------------------
def run_chug(P,phi):
    """Run the chugging model for injector softness P, starting from
    pressure fluctuation phi. Returns 'history': phi at every time step."""

    # --- Settings ---
    # phi = 0.01      # (was fixed here; now it is an input so the
    #                 #  ensemble members can start from different values)
    dt = 0.001        # size of one time jump (small = accurate)
    t_end = 120.0     # how long to simulate
    tau = 2.0         # combustion time lag (the TRUE value in my twin experiment)
    kappa=60.0        # strength of the saturation term
    lag = int(round(tau / dt))   # how many STEPS back tau is (= 2000)
                                 # round() because 0.001 isn't stored
                                 # exactly in binary (// gave 4999!)

    n_steps = int(t_end / dt)    # total number of steps (= 120000)
    history = []                 # the "notebook": phi at every step

    for k in range(n_steps):
        # Write today's pressure in the notebook FIRST,
        # so history[k] = phi at time k*dt
        history.append(phi)

        # Read the pressure from tau ago ("flip back 'lag' pages").
        # At the start (k < lag) there is no past yet -> use 0.0
        if k >=lag:
            phi_delayed=history[k-lag]
        else:
            phi_delayed = 0.0

        # Rate of change = nozzle + delayed injector + saturation
        dphi = -phi-P*phi_delayed-kappa*phi**3

        # Euler step: new = old + (rate of change) * dt
        phi = phi + dphi * dt

    # return is OUTSIDE the loop (same level as 'for'),
    # otherwise the function would stop after the first step
    return history


# ---------------------------------------------------------------------
# Stage 4 (tau input added in Stage 5): continue an existing run
# ---------------------------------------------------------------------
def step_forward(history, P,tau, n_steps):
    """Continue a run for n_steps more steps, starting from the LAST
    value in 'history'. Same equation as run_chug, but it picks up where
    the notebook left off, so I can stop at a reading, correct the last
    value, and carry on. tau is an input so each run can use its own
    time lag (wrong tau in Stage 5, each member's own guess in Stage 6)."""
    dt = 0.001
    #tau = 2.0        # (was fixed here before Stage 5)
    kappa = 60.0
    lag = int(round(tau / dt))

    for i in range(n_steps):
        # current page = the last page of the notebook
        k = len(history) - 1
        phi = history[k]

        # pressure from tau ago (0.0 if we are still in the first tau)
        if k >= lag:
            phi_delayed = history[k-lag]
        else:
            phi_delayed = 0.0

        # same equation + Euler step, then write the new page
        dphi = -phi - P*phi_delayed - kappa*phi**3
        phi = phi + dphi * dt
        history.append(phi)


# ---------------------------------------------------------------------
# Stage 6: covariance, written by hand (Python 3.9 has no
# statistics.covariance)
# ---------------------------------------------------------------------
def covariance(a, b):
    """How two lists move TOGETHER.
    + : when a is above its average, b tends to be above its average too
    - : when a is above its average, b tends to be below
    ~0: no link. covariance(a, a) is just the variance of a."""
    mean_a = statistics.mean(a)
    mean_b = statistics.mean(b)
    total = 0.0
    for i in range(len(a)):
        # (distance of a from its average) x (distance of b from its average)
        total = total + (a[i] - mean_a) * (b[i] - mean_b)
    return total / (len(a) - 1)      # N-1, same as the sample variance


# ---------------------------------------------------------------------
# Stage 4: the EnKF correction (stochastic EnKF, perturbed observations)
# ---------------------------------------------------------------------
def enkf_update(forecasts, reading, sigma):
    """Correct every member's forecast using one sensor reading.
    K = B / (B + R) decides who to trust:
        model unsure (B big)  -> K near 1 -> move towards the reading
        sensor noisy (R big)  -> K near 0 -> keep the forecast"""
    B = statistics.variance(forecasts)       # model's uncertainty (ensemble spread^2)
    R = sigma ** 2                           # sensor's uncertainty
    K = B / (B + R)                          # Kalman gain (brackets matter!)
    # print("K =", K)                        # handy for checking; prints once per reading

    analysis = []
    for f in forecasts:
        # each member gets its own slightly perturbed copy of the reading,
        # otherwise the ensemble spread shrinks too much
        y = reading + random.gauss(0, sigma)
        new = f + K * (y - f)                # move part of the way towards y
        analysis.append(new)
    return analysis


# ---------------------------------------------------------------------
# Stage 6: EnKF correction of phi AND tau (state augmentation)
# ---------------------------------------------------------------------
def enkf_update_aug(forecasts, taus, reading, sigma):
    """Like enkf_update, but each member also has its own tau guess.
    tau is never measured. It is corrected only through its LINK with phi:
    if members with bigger tau tend to have bigger phi (C > 0) and the
    reading says phi is lower, then the bigger tau guesses are wrong,
    so tau is pushed down (and the other way round)."""
    B = statistics.variance(forecasts)       # spread of phi
    C = covariance(taus, forecasts)          # link between tau and phi
    R = sigma ** 2
    K_phi = B / (B + R)                      # same gain as before, for phi
    K_tau = C / (B + R)                      # B swapped for C, for tau
                                             # (no link -> C ~ 0 -> tau stays)

    analysis = []
    new_taus = []
    for i in range(len(forecasts)):
        y = reading + random.gauss(0, sigma)
        surprise = y - forecasts[i]          # how far member i was from its reading
        analysis.append(forecasts[i] + K_phi * surprise)
        new_taus.append(taus[i] + K_tau * surprise)   # same surprise, different gain
    return analysis, new_taus


# =====================================================================
# STAGE 1 - Forward model: stable point vs chug point
# =====================================================================
history_stable = run_chug(1.13,0.01)   # stiff injector  (dP_LOX = 0.68 MPa)
history_chug = run_chug(5.56,0.01)     # soft injector   (dP_LOX = 0.108 MPa)
                                       # history_chug is my "real engine" (the truth)
                                       # for all the later stages

# --- Chug amplitude: biggest swing in the last 10 time units ---
# "King of the hill": keep the biggest abs(value) seen so far.
# abs() because a swing of -0.27 is as big as +0.27.
biggest = 0.0
for value in history_chug[-10000:]:      # last 10000 steps = last 10 time units
    if abs(value) > biggest:
        biggest = abs(value)
print(biggest)                           # expect ~0.2756 (thesis: 0.27)

# Fresh card for the stable case! (Reusing 'biggest' was a bug:
# it still held 0.2756 from the chug run.)
biggest_stable = 0.0
for value in history_stable[-10000:]:
    if abs(value) > biggest_stable:
        biggest_stable = abs(value)
print(biggest_stable)                    # expect ~1.57e-08 (died out)

# Quick checks
print(len(history_chug))                 # 120000 -> all steps returned
print(history_chug[-1])                  # last value, within +/-0.28


# =====================================================================
# STAGE 2 - Sensor: noisy readings of the truth
# A pressure sensor every 500 steps (0.5 theta_g, ~9 readings per chug
# cycle, so well above the Nyquist limit), with Gaussian noise sigma.
# =====================================================================
random.seed(1)          # fixed seed -> same "random" noise every run
sigma = 0.02            # sensor noise (2% of Pc)
obs = 500               # steps between readings
readings=[]

for k in range(0,len(history_chug),obs):
    truth = history_chug[k]                      # the real pressure at this step
    reading = truth + random.gauss(0,sigma)      # what the sensor reports
    readings.append(reading)

print(len(readings))            # 240 readings
print(history_chug[100000])     # truth at reading 200 ...
print(readings[200])            # ... and what the sensor said


# =====================================================================
# STAGE 3 - Ensemble: 20 runs from slightly different starts
# I don't know the exact starting pressure, so each member starts from
# a random guess around 0.01. No correction yet: I just watch how far
# apart they drift.
# =====================================================================
random.seed(2)
N=20                                     # number of ensemble members
ensemble = []
for i in range(N):
    phi_start = random.gauss(0.01, 0.005)        # each member's starting guess
    member = run_chug(5.56,phi_start)
    ensemble.append(member)

print(len(ensemble))        # 20 members
print(len(ensemble[0]))     # each one a full run of 120000 steps
print(ensemble[0][0])       # member 0's starting guess

# Ensemble mean and spread vs truth at three times.
# The spread GROWS (0.006 -> 0.09 -> 0.12): members drift out of phase,
# and the mean no longer follows the truth. This is why I need the EnKF.
for k in [0, 10000, 100000]:
    values = []
    for member in ensemble:
        values.append(member[k])
    print(k, statistics.mean(values), statistics.stdev(values), history_chug[k])


# =====================================================================
# STAGE 4 - EnKF with the correct model (tau = 2.0)
# Forecast -> correct with the reading -> forecast -> correct -> ...
# =====================================================================

# --- Check step_forward: 500 steps from 0.01 must match run_chug ---
test = [0.01]
step_forward(test, 5.56,2.0, 500)
print(len(test), test[-1], history_chug[500])    # last two numbers must be equal

# --- One single correction, at reading 200 ---
forecasts = []
for member in ensemble:
    forecasts.append(member[100000])

random.seed(3)
analysis = enkf_update(forecasts, readings[200], sigma)

# before vs after: the mean moves to the truth (-0.231 -> -0.290)
# and the spread shrinks (0.12 -> 0.019)
print(statistics.mean(forecasts), statistics.stdev(forecasts))
print(statistics.mean(analysis), statistics.stdev(analysis))

# --- The full filter: correct at EVERY reading ---
random.seed(4)
filtered = []
for member in ensemble:
    filtered.append([member[0]])    # each member's own notebook, same starting guess as Stage 3
estimates = []                      # my best guess (ensemble mean) after each correction

for j in range(len(readings)):

    # 1. each member's current value = the LAST page of its notebook
    forecasts = []
    for notebook in filtered:
        forecasts.append(notebook[-1])

    # 2. correct using reading number j
    analysis = enkf_update(forecasts, readings[j], sigma)

    # 3. write each corrected value back onto that member's last page
    for i in range(N):
        filtered[i][-1] = analysis[i]

    # 4. save the average of the corrected values
    estimates.append(statistics.mean(analysis))

    # 5. run every notebook forward to the next reading (500 steps)
    for notebook in filtered:
        step_forward(notebook, 5.56,2.0,500)

print(len(estimates), len(filtered[0]))
print(estimates[200], readings[200], history_chug[100000])

# --- Score: average error over the last 100 readings ---
# filter ~0.0007 vs sensor ~0.017 -> the filter is ~24x better
err_filter = 0.0
err_sensor = 0.0
for j in range(140, 240):
    truth = history_chug[j * 500]
    err_filter = err_filter + abs(estimates[j] - truth)
    err_sensor = err_sensor + abs(readings[j] - truth)
print(err_filter / 100, err_sensor / 100)


# =====================================================================
# STAGE 5 - EnKF with a WRONG model (tau = 1.6, truth is 2.0)
# In a real engine I never know tau exactly. Here every member uses the
# same wrong tau. The members drift together in the wrong direction, so
# they agree with each other, the spread collapses, K goes to ~0, and
# the filter ignores the sensor: "wrong but confident".
# Result: filter ~0.236 vs sensor ~0.017 -> ~14x WORSE than the sensor.
# (Model bias, as Dee (2005) warns; same failure as the bias-unaware
#  EnKF in Novoa, Racca & Magri 2024, Fig. 15.)
# =====================================================================
random.seed(4)              # same seed as Stage 4 -> fair comparison
tau_model = 1.6             # the wrong delay

filtered_wrong = []
for member in ensemble:
    filtered_wrong.append([member[0]])      # same starting guesses as Stage 4
estimates_wrong = []

# same loop as Stage 4, only the tau in step_forward is different
for j in range(len(readings)):
    forecasts = []
    for notebook in filtered_wrong:
        forecasts.append(notebook[-1])

    analysis = enkf_update(forecasts, readings[j], sigma)

    for i in range(N):
        filtered_wrong[i][-1] = analysis[i]

    estimates_wrong.append(statistics.mean(analysis))

    for notebook in filtered_wrong:
        step_forward(notebook, 5.56, tau_model, 500)   # every member runs with the WRONG tau

print(estimates_wrong[200], readings[200], history_chug[100000])

err_filter = 0.0
err_sensor = 0.0
for j in range(140, 240):
    truth = history_chug[j * 500]
    err_filter = err_filter + abs(estimates_wrong[j] - truth)
    err_sensor = err_sensor + abs(readings[j] - truth)
print(err_filter / 100, err_sensor / 100)


# =====================================================================
# STAGE 6 - Learn tau with the EnKF (state augmentation)
# Each member carries its OWN tau guess, starting around the wrong 1.6.
# At every reading the EnKF corrects phi AND tau (through the tau-phi
# covariance), and each member runs forward with its own tau.
# Same idea as Novoa & Magri (2022), who learned beta and tau of a
# Rijke tube this way.
# Result: mean tau 1.57 -> 2.0008 (truth 2.0), and
#         filter ~0.0020 vs sensor ~0.017 -> ~8.6x better than the sensor.
# =====================================================================

# --- Each member's starting tau guess ---
# The guesses must DISAGREE (spread 0.2): if all members had the same
# tau there would be no tau-phi link to learn from, and tau could never move.
random.seed(5)
taus = []
for i in range(N):                        # one guess per member
    tau_guess = random.gauss(1.6,0.2)     # centre = my wrong guess, spread = 0.2
    taus.append(tau_guess)

print(len(taus))
print(statistics.mean(taus), statistics.stdev(taus))    # ~1.56 (wrong), spread ~0.23

# --- Check my covariance function ---
# expect 2.0 (up together), -2.0 (opposite), 1.0 and 1 (= the variance)
print(covariance([1, 2, 3], [2, 4, 6]))
print(covariance([1, 2, 3], [6, 4, 2]))
print(covariance([1, 2, 3], [1, 2, 3]))
print(statistics.variance([1, 2, 3]))

# --- The filter that learns tau ---
random.seed(4)                             # same seed as Stages 4 and 5
filtered_aug = []
for member in ensemble:
    filtered_aug.append([member[0]])       # same starting guesses as Stages 4 and 5
estimates_aug = []                         # ensemble mean of phi after each correction
tau_means = []                             # ensemble mean of tau after each correction

for j in range(len(readings)):
    forecasts = []
    for notebook in filtered_aug:
        forecasts.append(notebook[-1])

    # correct phi AND tau (the corrected tau guesses replace the old ones)
    analysis, taus = enkf_update_aug(forecasts, taus, readings[j], sigma)

    for i in range(N):
        filtered_aug[i][-1] = analysis[i]

    estimates_aug.append(statistics.mean(analysis))
    tau_means.append(statistics.mean(taus))       # average tau after this correction

    # each member runs forward with ITS OWN tau
    for i in range(N):
        step_forward(filtered_aug[i], 5.56, taus[i], 500)

print(estimates_aug[200], readings[200], history_chug[100000])

# how tau moved: 1.57 -> 1.78 -> 1.88 -> 1.99 -> 2.00 -> 2.0008
for j in [0, 10, 20, 50, 100, 239]:
    print(j, tau_means[j])

err_filter = 0.0
err_sensor = 0.0
for j in range(140, 240):
    truth = history_chug[j * 500]
    err_filter = err_filter + abs(estimates_aug[j] - truth)
    err_sensor = err_sensor + abs(readings[j] - truth)
print(err_filter / 100, err_sensor / 100)

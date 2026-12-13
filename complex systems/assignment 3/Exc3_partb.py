"""
3. Homework (Complex Systems Block) - parts 1b and 2b (print and discuss)
Group 9: Bedia Nur ELMAS (5620510), Hatice AY (5620335), Mahyar Naeimi (5022688)

1b: N = 200 SSA realisations of the Schloegl model up to T = 5, histogram of x1(T).
2b: explicit Euler vs. analytical solution of the PK model for several time steps,
    mean error vs. step size, and time of maximum concentration.
Sources: Gillespie DT (1977) J Phys Chem 81:2340-2361 (SSA); Schloegl F (1972)
Z Phys 253:147-161 (model); Homework sheet 3, Prof. Dr. Max von Kleist, FU Berlin.
Libraries: NumPy (Harris et al. 2020), Matplotlib (Hunter 2007).
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------- Homework 1b: Schloegl model, N = 200 ----------------
k1, k2, k3, k4 = 0.15, 0.0015, 20.0, 3.5
stoich = np.array([1, -1, 1, -1])
T = 5.0
N = 200


def ssa_schloegl(x_start=40, T=5.0):
    """One SSA trajectory (same random-number order as Exc3Task1.py)."""
    t, x = 0.0, x_start
    times, values = [t], [x]
    while True:
        a = np.array([k1 * x * (x - 1), k2 * x * (x - 1) * (x - 2), k3, k4 * x])
        a0 = a.sum()
        tau = -np.log(np.random.rand()) / a0
        if t + tau > T:
            break  # the state at T is the current state
        j = np.searchsorted(np.cumsum(a) / a0, np.random.rand())
        t += tau
        x += stoich[j]
        times.append(t)
        values.append(x)
    return np.array(times), np.array(values)


with open("Input.txt") as f:
    seed = int(f.readline())
np.random.seed(seed)

trajs = [ssa_schloegl() for _ in range(N)]
xT = np.array([v[-1] for _, v in trajs])
mean_xT = xT.mean()

# Fixed points of the deterministic rate equation (cubic polynomial in x)
# dx/dt = k1 x(x-1) - k2 x(x-1)(x-2) + k3 - k4 x
coef = [-k2, k1 + 3 * k2, -k1 - 2 * k2 - k4, k3]
fixed = np.sort(np.roots(coef).real)

low = xT[xT < fixed[1]]
high = xT[xT >= fixed[1]]
print("1b: seed=%d, N=%d" % (seed, N))
print("  sample mean x1(T) = %.2f, median = %.1f, SD = %.2f" % (mean_xT, np.median(xT), xT.std(ddof=1)))
print("  deterministic fixed points:", np.round(fixed, 2))
print("  low mode: n=%d mean=%.1f | high mode: n=%d mean=%.1f" % (len(low), low.mean(), len(high), high.mean()))
print("  runs with x1(T) within +-5 of the sample mean: %d" % np.sum(np.abs(xT - mean_xT) <= 5))
print("  low-mode mean %.1f, high-mode median %.1f" % (low.mean(), np.median(high)))

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for tt, vv in trajs[:20]:
    ax[0].step(tt, vv, where="post", lw=0.7, alpha=0.8)
for fp, ls in zip(fixed, ["--", ":", "--"]):
    ax[0].axhline(fp, color="k", ls=ls, lw=0.8)
ax[0].set_xlabel("time t")
ax[0].set_ylabel("x1")
ax[0].set_title("20 of 200 SSA trajectories (dashed: stable, dotted: unstable fixed point)", fontsize=8.5)
ax[1].hist(xT, bins=np.arange(0, xT.max() + 10, 5), color="#5b8db8", edgecolor="white")
ax[1].axvline(mean_xT, color="red", lw=2, label="sample mean = %.1f" % mean_xT)
ax[1].set_xlabel("x1(T = 5)")
ax[1].set_ylabel("number of realisations")
ax[1].set_title("Histogram of x1 at T = 5 (N = %d, seed %d)" % (N, seed), fontsize=9)
ax[1].set_ylim(0, ax[1].get_ylim()[1] * 1.25)
ax[1].legend(loc="upper center")
plt.tight_layout()
plt.savefig("fig_task1b.png", dpi=150)

# ---------------- Homework 2b: PK model, Euler vs. analytical ----------------
ka, ke = 0.5, 0.3
dose = 200.0
t_final = 24
dts = [0.01, 0.05, 0.1, 0.5, 1.0]


def analytic(t):
    """Exact solution x1(t) of the linear ODE system."""
    return dose * ka / (ka - ke) * (np.exp(-ke * t) - np.exp(-ka * t))


def euler(dt):
    """Explicit Euler for dx0/dt = -ka x0, dx1/dt = ka x0 - ke x1."""
    n = int(round(t_final / dt))
    x0, x1 = dose, 0.0
    xs = [x1]
    for _ in range(n):
        x0, x1 = x0 + dt * (-ka * x0), x1 + dt * (ka * x0 - ke * x1)
        xs.append(x1)
    return np.arange(n + 1) * dt, np.array(xs)


t_fine = np.linspace(0, t_final, 2001)
errors = []
fig, axs = plt.subplots(2, 3, figsize=(12, 6.8))
for ax, dt in zip(axs.flat, dts):
    t, x1 = euler(dt)
    Nt = len(t) - 1
    err = np.sum(np.abs(x1 - analytic(t))) / Nt  # eq. (12) of the sheet
    errors.append(err)
    ax.plot(t_fine, analytic(t_fine), "k", lw=1.5, label="analytical y(t)")
    ax.plot(t, x1, "o--" if dt >= 0.5 else "--", color="tab:orange", ms=3, label="explicit Euler")
    ax.set_title("dt = %g, mean error = %.4f" % (dt, err), fontsize=9)
    ax.set_xlabel("time [h]")
    ax.set_ylabel("x1 [mg/L]")
    ax.legend(fontsize=7)
ax = axs.flat[5]
ax.loglog(dts, errors, "o-", label="mean error")
ax.loglog(dts, errors[0] * np.array(dts) / dts[0], "k:", label="slope 1 (O(dt))")
ax.set_xlabel("step size dt")
ax.set_ylabel("mean error")
ax.set_title("Error vs. step size (log-log)", fontsize=9)
ax.legend(fontsize=7)
plt.tight_layout()
plt.savefig("fig_task2b.png", dpi=150)

print("2b(ii): mean error per dt")
for dt, e in zip(dts, errors):
    print("  dt=%-5g error=%.5f  error/dt=%.4f" % (dt, e, e / dt))

# 2b(iii): time of maximum, dy/dt = 0  ->  t_max = ln(ka/ke) / (ka - ke)
t_max = np.log(ka / ke) / (ka - ke)
c_max = analytic(t_max)
print("2b(iii): t_max = %.4f h, c_max = %.3f mg/L" % (t_max, c_max))
for dt in dts:
    t, x1 = euler(dt)
    i = np.argmax(x1)
    print("  Euler dt=%-5g peak at t=%.2f, value %.3f" % (dt, t[i], x1[i]))

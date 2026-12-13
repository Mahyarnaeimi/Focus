"""
3. Homework (Complex Systems Block) - Introduction to Focus Areas
GROUP 9
Bedia Nur ELMAS (5620510), Hatice AY (5620335), Mahyar Naeimi (5620668)

Homework 1a: Gillespie SSA of the Schloegl model.
Sources: Gillespie DT (1977) J Phys Chem 81:2340-2361; Homework sheet 3,
Prof. Dr. Max von Kleist, FU Berlin.
"""

import numpy as np

# parameters
k1, k2, k3, k4 = 0.15, 0.0015, 20.0, 3.5
x_start = 40
T = 5

# Read Input.txt
f = open("Input.txt")
seed = int(f.readline())
N = int(f.readline())
f.close()

np.random.seed(seed)

# We will collect the x1 value of each simulation at T = 5 (for the histogram)
x_final_values = []

for y in range(1, N + 1):
    t = 0.0
    x = x_start
    times = [t]
    values = [x]

    while True:
        # propensities
        a1 = k1 * x * (x - 1)
        a2 = k2 * x * (x - 1) * (x - 2)
        a3 = k3
        a4 = k4 * x
        a0 = a1 + a2 + a3 + a4

        if a0 <= 0:
            break

        # time until next reaction
        u1 = np.random.rand()
        tau = -np.log(u1) / a0

        # if we exceed T, stop and do not save the state beyond T
        if t + tau > T:
            break

        t = t + tau

        # which reaction occurred?
        r = np.random.rand() * a0  # drawn only after the check above
        if r < a1:
            x = x + 1
        elif r < a1 + a2:
            x = x - 1
        elif r < a1 + a2 + a3:
            x = x + 1
        else:
            x = x - 1

        times.append(t)
        values.append(x)

    # x at time T is the last value before exiting the loop
    x_final_values.append(x)

    # write to file (Task1Traj1.txt ... Task1TrajN.txt)
    dosya = open("Task1Traj" + str(y) + ".txt", "w")
    dosya.write(",".join("%1.3f" % z for z in times) + "\n")
    dosya.write(",".join("%1.3f" % v for v in values) + "\n")
    dosya.close()

print(f"{N} simulations completed successfully and files saved.")

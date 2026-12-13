"""
3. Homework (Complex Systems Block) - Introduction to Focus Areas
GROUP 9
Bedia Nur ELMAS (5620510), Hatice AY (5620335), Mahyar Naeimi (5620668)

Homework 2a: PK model x0 -> x1 -> (elimination), explicit Euler with dt = 1.
dx0/dt = -ka*x0,  dx1/dt = ka*x0 - ke*x1
Source: Homework sheet 3, Prof. Dr. Max von Kleist, FU Berlin.
"""

import numpy as np

ka = 0.5
ke = 0.3
dt = 1
t_final = 24

x0 = 200.0
x1 = 0.0

n = int(round(t_final / dt))

times = [0.0]
x1_values = [x1]

for i in range(n):
    # explicit Euler: new value = old value + dt * derivative
    dx0 = -ka * x0
    dx1 = ka * x0 - ke * x1
    x0 = x0 + dt * dx0
    x1 = x1 + dt * dx1
    times.append((i + 1) * dt)
    x1_values.append(x1)

output_file = open("Task2aTraj.txt", "w")
output_file.write(",".join("%1.2f" % t for t in times) + "\n")
output_file.write(",".join("%1.2f" % v for v in x1_values) + "\n")
output_file.close()

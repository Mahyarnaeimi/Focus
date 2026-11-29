# provided to you by the best bioinformatics lecturer you'll ever have (starts with M, ends with t)

import numpy as np

# A: -----Fixed Quantities-----
#0. initial state
X0 = np.loadtxt('Input.txt')

X = X0.copy()
# ===> fill here, everywhere where a "..." is <===

#1. Stoichiometric matrix
S = np.array([[1, -1, -1,  0,  1],   #x1
              [0,  0,  1, -1, -1],   #x2
              [0,  0,  0,  0,  1],   #x3
              [0,  0, -1,  0,  0]]); #x4 

#2. reaction parameters
k = [5, 3, 12, 7, 3];   


# B: functions that depend on the state of the system X
def ReactionRates(k,X):
        R = np.zeros(5)
        R[0] = k[0]                 # r1 = k1             (zero order)
        R[1] = k[1] * X[0]          # r2 = k2 * x1        (first order)
        R[2] = k[2] * X[0] * X[3]   # r3 = k3 * x1 * x4   (second order)
        R[3] = k[3] * X[1]          # r4 = k4 * x2        (first order)
        R[4] = k[4] * X[1]          # r5 = k5 * x2        (first order)
        return R
# ===>       -----------------------     <===

# compute reaction propensities/rates
R = ReactionRates(k,X)

#compute the value of the ode with time step delta_t = 1
dX = np.dot(S,R)

##a) save stoichiometric Matrix
np.savetxt('SMatrix.txt',S,delimiter = ',',fmt='%1.0f');
##b) save ODE value as float with 2 digits after the comma (determined with the c-style precision argument e.g. '%3.2f')
np.savetxt('ODEValue.txt',dX,delimiter=',',fmt='%1.2f');


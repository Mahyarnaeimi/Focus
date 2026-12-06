import numpy as np

In = np.loadtxt('Input.txt')
np.random.seed(seed=int(In[0]))
NrSimulations = int(In[1])

lam, delta, beta, kr = 1e-4, 1e-8, 5e-5, 0.3
S = np.array([[1, -1, -1,  0,  0,  0],
              [0,  0,  1, -1, -1,  0],
              [0,  0,  0,  0,  1, -1],
              [0,  0,  0,  1,  0,  0]])

def propensities(X):
    X1, X2, X3, X4 = X
    return np.array([lam, X1*delta, X1*X2*beta, X2*3e7*delta, X2*kr, X3*delta])

def SSA(X0, T):
    X = np.array(X0, dtype=float)
    t = 0.0
    times, states = [t], [X.copy()]
    while True:
        a = propensities(X)
        a0 = a.sum()
        if a0 <= 0:
            break
        t += -np.log(np.random.rand())/a0
        if t > T:
            break
        j = np.searchsorted(np.cumsum(a), np.random.rand()*a0)
        X += S[:, j]
        times.append(t)
        states.append(X.copy())
    return np.array(states), np.array(times)

if __name__ == '__main__':
    X0 = [lam/delta, 20, 0, 0]
    for i in range(NrSimulations):
        states, times = SSA(X0, 10.0)
        Output = np.concatenate((np.array(times, ndmin=2), np.array(states[:, 1], ndmin=2)), axis=0)
        np.savetxt('Task1Traj'+str(i+1)+'.txt', Output, delimiter=',', fmt='%1.3f')

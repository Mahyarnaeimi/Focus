import numpy as np

In = np.loadtxt('Input.txt')
np.random.seed(seed=int(In[0]))
kinf_all = np.loadtxt('kinf.txt')

# Polack et al. 2020, Table 2, placebo group
N_PART = 17511
SURV_T = 2.222e3
FOLLOWUP = SURV_T / N_PART

def dropout_rate(kinf):
    return 1.0/FOLLOWUP - kinf

def trial_SSA(kinf, kdr, S0):
    S, I, t = S0, 0, 0.0
    times, infected = [0.0], [0]
    while S > 0:
        a1, a2 = kdr*S, kinf*S
        a0 = a1 + a2
        t += -np.log(np.random.rand())/a0
        if np.random.rand()*a0 < a1:
            S -= 1
        else:
            S -= 1
            I += 1
            times.append(t)
            infected.append(I)
    return np.array(times), np.array(infected), t

if __name__ == '__main__':
    kinf = kinf_all[0]
    times, infected, tend = trial_SSA(kinf, dropout_rate(kinf), N_PART)
    Output = np.concatenate((np.array(times, ndmin=2), np.array(infected, ndmin=2)), axis=0)
    np.savetxt('Task2Infected.txt', Output, delimiter=',', fmt='%1.3f')

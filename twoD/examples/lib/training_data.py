__all__ = ['GP_sampling_square_exp', 'GP_sampling_exp', 'GP_sampling_concentrated']

import scipy.sparse as ss
import scipy.sparse.linalg as sla
import numpy as np
import scipy.sparse as ss
from scipy.sparse.linalg import spsolve
import seaborn as sns
import matplotlib.pyplot as plt

# ------------------------ part 1: training data construction for GP case ------------------------

def GP_sampling_square_exp(x, cl, num):

    MC_samples = []
    rng = np.random.RandomState(14)

    def cov(xs, ys, l, sigma=1):
        dx = np.expand_dims(xs, 1) - np.expand_dims(ys, 0)
        return (sigma ** 2) * np.exp(-((dx / l) ** 2) / 2)

    def m(xs):
        return np.zeros_like(xs)
    
    mean = m(xs=x)
    cov = cov(xs=x, ys=x, l=cl, sigma=1)
    for k in range(num):
        data = rng.multivariate_normal(mean, cov)
        MC_samples.append(data)
    MC_samples = np.array(MC_samples)

    return MC_samples



def GP_sampling_exp(x, cl, num):

    MC_samples = []
    rng = np.random.RandomState(14)

    def cov(xs, ys, l, sigma=1):
        dx = np.abs(np.expand_dims(xs, 1) - np.expand_dims(ys, 0))
        return (sigma ** 2) * np.exp(-(dx / l))

    def m(xs):
        return np.zeros_like(xs)
    
    mean = m(xs=x)
    cov = cov(xs=x, ys=x, l=cl, sigma=1)
    for k in range(num):
        data = rng.multivariate_normal(mean, cov)
        MC_samples.append(data)
    MC_samples = np.array(MC_samples)

    return MC_samples

def GP_sampling_concentrated(x, cl, num):

    MC_samples = []
    rng = np.random.RandomState(14)

    def cov(xs, ys, l, sigma=1):

        dx = np.expand_dims(xs, 1) - np.expand_dims(ys, 0)
        return (sigma ** 2) * np.exp(-((dx / l) ** 2) / 2)

    def m(xs):
        return np.zeros_like(xs)
    
    mean = m(xs=x)
    cov = cov(xs=x, ys=x, l=cl, sigma=1)
    for k in range(num):
        data = rng.multivariate_normal(mean, cov)
        data = (1-x*x) * data
        MC_samples.append(data)
    MC_samples = np.array(MC_samples)

    return MC_samples

# ------------------------ part 2: training data construction for SDE case ------------------------

class SDE():
    def __init__(self, mesh_size):
        super(SDE, self).__init__()
        self.mesh_size = mesh_size

    def khat_k(self, xs, ys, l):
        dx = np.expand_dims(xs, 1) - np.expand_dims(ys, 0)
        return (4/25) * np.exp(-((dx/l) ** 2))

    def khat_m(self, x):
        return np.zeros_like(x)

    def k_Y(self, k_X, khat_Y):
        k_Y = np.exp(0.2 * np.sin(1.5 * np.pi * (k_X+1)) + khat_Y)
        return k_Y

    def f_k(self, xs, ys, a, sigma, l):
        dx = np.expand_dims(xs, 1) - np.expand_dims(ys, 0)
        return (sigma ** 2) * (9/400) * np.exp(- ((dx / l) ** 2) / (a ** 2))

    def f_m(self, x):
        return np.zeros_like(x) + 0.5

    def u_solve(self, k, f):
        h = 2/self.mesh_size

        diag_up = (np.roll(k,-1) + 4*k - np.roll(k,1))[1:-2]
        diag_down = (np.roll(k,1) + 4*k - np.roll(k,-1))[2:-1]
        diag = -8 * k[1:-1]
        A = ss.csr_matrix(np.diag(diag) + np.diag(diag_up,1) + np.diag(diag_down,-1))

        f = f[1:-1]
        b = - 40 * (h**2) * f
        
        # solve the system
        u = sla.spsolve(A,b)
        zero = np.array([0])
        u = np.concatenate((zero,u,zero),axis=0)
        return u

    def forward(self, Num, kL, fL, a):
        k_samples = []
        f_samples = []
        u_samples = []
        
        rng = np.random.RandomState(10)
        x = np.linspace(-1, 1, self.mesh_size+1)

        mean_k = self.khat_m(x)
        cov_k = self.khat_k(x,x,l=kL)
        mean_f = self.f_m(x)
        cov_f = self.f_k(x,x,a=a,sigma=1,l=fL)
        
        Yk = rng.multivariate_normal(mean_k, cov_k, Num)
        Yf = rng.multivariate_normal(mean_f, cov_f, Num)

        for i in range(Num):
            k = self.k_Y(x,Yk[i])
            f = Yf[i]
            u = self.u_solve(k, f)
            k_samples.append(k)
            f_samples.append(f)
            u_samples.append(u)
        
        k_samples = np.array(k_samples)
        f_samples = np.array(f_samples)
        u_samples = np.array(u_samples)

        return k_samples, f_samples, u_samples

def samples_plot(data, flag_sensor):
    plt.fig, ax = plt.subplots()
    x = np.linspace(-1, 1, len(data[0, :]))
    sensor_position = np.linspace(-1, 1, flag_sensor)
    lower_bound = np.min(np.min(np.array(data)))
    upper_bound = np.max(np.max(np.array(data)))
    for i in range(20):
        ax.plot(x, data[i, :], linewidth = 1)
    plt.grid(True, axis='x', linestyle='solid')

    plt.savefig(f'f_sample_0.08.eps', bbox_inches='tight', dpi=300)
    plt.show()

# --------------------- part 3: construct the training data if directly runned ----------------------

if __name__ == "__main__":

    # convey the parameters from command line
    import argparse
    parser = argparse.ArgumentParser(description='manual to this script')
    parser.add_argument('--case', type=str, default = 'ODE')
    parser.add_argument('--mesh_size', type=int, default = 100)
    parser.add_argument('--data_size', type=int, default = 1000)
    args = parser.parse_args()

    Case = args.case
    if Case == 'ODE':
        lengthscale_k = 1.0
        lengthscale_f = 0.2
        a = 1.0
    if Case == 'ODE_high':
        lengthscale_k = 1.0
        lengthscale_f = 0.2
        a = 0.02 or 0.08

    mesh_size = args.mesh_size
    dataset_size = args.data_size

    if Case == 'ODE' or 'ODE_khigh' or 'ODE_fhigh' or 'ODE_kfhigh':
        SDE_data = SDE(mesh_size=args.mesh_size)
        k_samples, f_samples, u_samples = SDE_data.forward(args.data_size, kL=1.0, fL=0.2, a=0.08)
        samples_plot(f_samples, 21)

    
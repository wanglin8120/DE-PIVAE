import sys

sys.path.append(r'../')

import numpy as np
import torch
import torch.optim as optim
import time
import random
from lib.models import PIVAE_SDE, MMD_loss
from lib.data_loader import trainingset_construct_SDE
from lib.visualization import *
import os
import argparse

parser = argparse.ArgumentParser(description='manual to this script')
parser.add_argument('--data_size', type=int, default=1000)
parser.add_argument('--u_sensor', type=int, default=2)
parser.add_argument('--k_sensor', type=int, default=13)
parser.add_argument('--f_sensor', type=int, default=21)
parser.add_argument('--latent_dim', type=int, default=4)
parser.add_argument('--batch_val', type=int, default=100)
parser.add_argument('--epoch', type=int, default=10000)
parser.add_argument('--lr', type=float, default=0.001)
parser.add_argument('--mesh_size', type=int, default=100)
args = parser.parse_args()

if torch.cuda.is_available():
    device_name = 'cuda'
else:
    device_name = 'cpu'
device = torch.device(device_name)

def setup_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
seed = 3212
setup_seed(seed)

def additive_gaussian_noise_measure(input, noise_scale, noise_scale_high, indices, with_noise=False):
    if noise_scale_high is None:
        _noise_scale = noise_scale
    else:
        _noise_scale = np.random.uniform(noise_scale, noise_scale_high, size=input.shape[1])

    noise = np.zeros_like(input)

    if indices is not None:
        noise[:, indices] = np.random.randn(input.shape[0], len(indices)) * _noise_scale#[indices]
    else:
        noise = np.random.randn(*input.shape) * _noise_scale

    output = input + noise

    if with_noise:
        return output, noise
    else:
        return output


def uniform_noise_measure(input, noise_scale, indices=None, with_noise=False):
    noise = np.zeros_like(input)

    if indices is not None:
        noise[:, indices] = ((np.random.rand(input.shape[0], len(indices)) * 2.) - 1.) * noise_scale
    else:
        noise = ((np.random.rand(*input.shape) * 2.) - 1.) * noise_scale

    output = input + noise

    if with_noise:
        return output, noise
    else:
        return output


def mixture_noise_measure(input, noise_scale_list, mixture_rate_list, indices=None, with_noise=False):
    data_size, num = input.shape

    rand = np.random.rand(data_size, num)
    cumsum = np.cumsum([0] + mixture_rate_list)
    noise = np.zeros_like(input)

    for j, noise_scale in enumerate(noise_scale_list):
        inds = (rand >= cumsum[j]) * (rand < cumsum[j + 1])

        if indices is not None:
            relevant_inds = inds[:, indices]
            if j == len(noise_scale_list) - 1:
                noise[relevant_inds] = ((np.random.rand(np.sum(relevant_inds)) * 2) - 1) * noise_scale
            else:
                noise[relevant_inds] = np.random.randn(np.sum(relevant_inds)) * noise_scale
        else:
            if j == len(noise_scale_list) - 1:
                noise[inds] = ((np.random.rand(np.sum(inds)) * 2) - 1) * noise_scale
            else:
                noise[inds] = np.random.randn(np.sum(inds)) * noise_scale

    output = input + noise

    if with_noise:
        return output, noise
    else:
        return output


def criterion(u, k, f, u_recon, k_recon, f_recon, z, device):
    MMD = MMD_loss()
    recon = torch.cat((u_recon, k_recon, f_recon), dim=1)
    ref = torch.cat((u, k, f), dim=1)
    loss_recon = MMD(recon, ref)
    zc = torch.randn_like(z).to(device)
    KLD = MMD(z, zc)

    return KLD + loss_recon


def train(epoch, train_loader, model, optimize_operator, criterion, device):
    train_loss = 0
    for batch_idx, (u, k, f, u_coor, k_coor, f_coor) in enumerate(train_loader):
        u = u.to(device)
        k = k.to(device)
        f = f.to(device)
        u_coor = u_coor.to(device)
        k_coor = k_coor.to(device)
        f_coor = f_coor.to(device)

        optimize_operator.zero_grad()
        u_recon, k_recon, f_recon, n, Z = model.forward(u, k, f, u_coor, k_coor, f_coor)
        k_recon = k_recon + n
        loss = criterion(u, k, f, u_recon, k_recon, f_recon, Z, device)
        loss.backward()
        train_loss += loss.item()
        optimize_operator.step()

    return model, train_loss


u_data = np.load(file='../database/SDE/u_ODE.npy')[0:args.data_size]
k_data = np.load(file='../database/SDE/k_ODE.npy')[0:args.data_size]
f_data = np.load(file='../database/SDE/f_ODE.npy')[0:args.data_size]

n_validate = 101
test_coor = np.floor(np.linspace(0, 1, n_validate) * args.mesh_size).astype(int)
u_test = u_data[:, test_coor]
k_test = k_data[:, test_coor]
f_test = f_data[:, test_coor]
true_mean_u = torch.mean(torch.from_numpy(u_test), axis=0).type(torch.float).to(device)
true_std_u = std_cal(torch.from_numpy(u_test)).type(torch.float).to(device)
true_mean_k = torch.mean(torch.from_numpy(k_test), axis=0).type(torch.float).to(device)
true_std_k = std_cal(torch.from_numpy(k_test)).type(torch.float).to(device)

nblock = 3
width = 128
nblock1 = 3
width1 = 128
model = PIVAE_SDE(args.latent_dim, args.u_sensor, args.k_sensor, args.f_sensor, nblock, width, nblock1, width1, device).to(device)
optimize_operator = optim.Adam(model.parameters(), lr=args.lr, betas=(0.5, 0.9))

u_coor = np.linspace(-1, 1, args.u_sensor) * np.ones([len(u_data), args.u_sensor])
k_coor = np.linspace(-1, 1, args.k_sensor) * np.ones([len(k_data), args.k_sensor])
f_coor = np.linspace(-1, 1, args.f_sensor) * np.ones([len(f_data), args.f_sensor])
x_u_coor = np.floor(np.linspace(0, 1, args.u_sensor) * args.mesh_size).astype(int)
x_k_coor = np.floor(np.linspace(0, 1, args.k_sensor) * args.mesh_size).astype(int)
x_f_coor = np.floor(np.linspace(0, 1, args.f_sensor) * args.mesh_size).astype(int)
k_training_data = k_data[0:args.data_size, x_k_coor]
u_training_data = u_data[0:args.data_size, x_u_coor]
f_training_data = f_data[0:args.data_size, x_f_coor]

k_training_data = additive_gaussian_noise_measure(k_training_data,
                                                  noise_scale=0.8,
                                                  noise_scale_high=None,
                                                  indices=[1,3,5,7,9,11],
                                                  with_noise=False)

VAE_train_loader = trainingset_construct_SDE(u_data=u_training_data, k_data=k_training_data, f_data=f_training_data,
                                             x_u=u_coor, x_k=k_coor, x_f=f_coor, batch_val=args.batch_val)

u_mean_error = []
u_std_error = []
k_mean_error = []
k_std_error = []
time_history = []
loss_history = []
if __name__ == "__main__":
    for epoch in range(0, args.epoch+1):

        if epoch % 100 == 0:
            print('epoch:', epoch)

            with torch.no_grad():

                z = torch.randn(1000, args.latent_dim).to(device)
                coordinate = (torch.linspace(-1, 1, steps=n_validate) * torch.ones((1000, n_validate))).to(device)
                u_recon = model.u_decoder(model.combine_xz(coordinate, z)).view(-1, n_validate)
                k_recon = model.k_decoder(model.combine_xz(coordinate, z)).view(-1, n_validate)

                mean_u = torch.mean(u_recon, axis=0)
                std_u = std_cal(u_recon)
                mean_k = torch.mean(k_recon, axis=0)
                std_k = std_cal(k_recon)
                mean_L2_error_u = (torch.norm(mean_u - true_mean_u) / torch.norm(true_mean_u)).cpu().numpy()
                std_L2_error_u = (torch.norm(std_u - true_std_u) / torch.norm(true_std_u)).cpu().numpy()
                print('u mean error:', mean_L2_error_u, 'u std error:', std_L2_error_u)

                mean_L2_error_k = (torch.norm(mean_k - true_mean_k) / torch.norm(true_mean_k)).cpu().numpy()
                std_L2_error_k = (torch.norm(std_k - true_std_k) / torch.norm(true_std_k)).cpu().numpy()
                print('k mean error:', mean_L2_error_k, 'k std error:', std_L2_error_k)
                if epoch %100 == 0 or epoch == 0:
                    u_mean_error.append(mean_L2_error_u)
                    u_std_error.append(std_L2_error_u)
                    k_mean_error.append(mean_L2_error_k)
                    k_std_error.append(std_L2_error_k)
        time_start = time.time()
        model,train_loss = train(epoch, VAE_train_loader, model, optimize_operator, criterion, device_name)
        time_stop = time.time()
        loss_history.append(train_loss)
        time_history.append(time_stop - time_start)

    '''np.save(f"result/vae_u_mean_error.npy", u_mean_error)
    np.save(f"result/vae_u_std_error.npy", u_std_error)
    np.save(f"result/vae_k_mean_error.npy", k_mean_error)
    np.save(f"result/vae_k_std_error.npy", k_std_error)
    np.save(f"result/loss.npy", loss_history)
    torch.save(model, 'result/model_fhigh.pkl')
    print(f"time = {np.mean(time_history)}")
    print(f"Last ====== "
          f"u_mean_error = {np.mean(u_mean_error)}, u_std_error = {np.mean(u_std_error)},"
          f"k_mean_error = {np.mean(k_mean_error)}, k_std_error = {np.mean(k_std_error)}, time = {np.mean(time_history)}")
    torch.save(model, f"result/vae.pth")'''



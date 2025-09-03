import sys
sys.path.append(r'../')
import numpy as np
import torch
import torch.optim as optim
import time
import random
from fipy import *
from twoD.de_pivae.lib.models import PIVAE_SDE, MMD_loss
from twoD.de_pivae.lib.data_loader import trainingset_construct_SDE
from twoD.de_pivae.lib.visualization import *
import os
import argparse

parser = argparse.ArgumentParser(description='manual to this script')
parser.add_argument('--data_size', type=int, default=4096)
parser.add_argument('--u_sensor', type=int, default=64)
parser.add_argument('--k_sensor', type=int, default=36)
parser.add_argument('--f_sensor', type=int, default=100)
parser.add_argument('--latent_dim', type=int, default=10)
parser.add_argument('--batch_val', type=int, default=512)
parser.add_argument('--epoch', type=int, default=2000)
parser.add_argument('--lr', type=float, default=0.0001)
parser.add_argument('--mesh_size', type=int, default=32)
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

def additive_gaussian_noise_measure(input,noise_scale,noise_scale_high,with_noise=False):
    if noise_scale_high is None:
        _noise_scale = noise_scale
    else:
        _noise_scale = np.random.uniform(noise_scale, noise_scale_high, size=input.shape)
    noise = np.random.randn(*input.shape) * _noise_scale
    output = input + noise
    if with_noise:
        return output, noise
    else:
        return output

def uniform_noise_measure(input,noise_scale,with_noise=False):
    noise = ((np.random.rand(*input.shape)* 2.) - 1.) * noise_scale
    output = input + noise
    if with_noise:
        return output, noise
    else:
        return output

def mixture_noise_measure(input, noise_scale_list, mixture_rate_list, with_noise=False):
    data_size, num = input.shape
    rand = np.random.rand(data_size, num)
    cumsum = np.cumsum([0] + mixture_rate_list)
    noise = np.zeros((data_size, num))
    for j, noise_scale in enumerate(noise_scale_list):
        inds = (rand >= cumsum[j]) * (rand < cumsum[j + 1])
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

def neumann(x_u_bottom1, x_u_bottom2,x_u_top1, x_u_top2, u_bottom, k_bottom, u_top, k_top):

    du_dx1 = torch.autograd.grad(u_bottom, x_u_bottom1, grad_outputs=torch.ones_like(u_bottom),
                                 create_graph=True)[0]
    du_dx2 = torch.autograd.grad(u_bottom, x_u_bottom2, grad_outputs=torch.ones_like(u_bottom),
                                 create_graph=True)[0]

    n = torch.tensor([0.0, -1.0], device=device)
    flux_bottom = k_bottom * du_dx1 * n[0] + k_bottom * du_dx2 * n[1]

    du_dx1_top = torch.autograd.grad(u_top, x_u_top1, grad_outputs=torch.ones_like(u_top),
                                     create_graph=True)[0]
    du_dx2_top = torch.autograd.grad(u_top, x_u_top2, grad_outputs=torch.ones_like(u_top),
                                     create_graph=True)[0]

    n_top = torch.tensor([0.0, 1.0], device=device)

    flux_top = k_top * du_dx1_top * n_top[0] + k_top * du_dx2_top * n_top[1]

    return flux_bottom, flux_top

def train(train_loader, model, optimize_operator, criterion, device):
    train_loss = 0
    for batch_idx, (u, k, f, u_coor, k_coor, f_coor) in enumerate(train_loader):
        u = u.to(device)
        k = k.to(device)
        f = f.to(device)
        u_coor = u_coor.to(device)
        k_coor = k_coor.to(device)
        f_coor = f_coor.to(device)

        u_x1, u_x2 = u_coor[..., 0:1], u_coor[..., 1:2]
        k_x1, k_x2 = k_coor[..., 0:1], k_coor[..., 1:2]
        f_x1, f_x2 = f_coor[..., 0:1], f_coor[..., 1:2]

        optimize_operator.zero_grad()
        u_recon, k_recon, f_recon, noise, Z = model.forward(u, k, f, u_x1, u_x2, k_x1, k_x2, f_x1, f_x2)
        k_recon = k_recon + noise
        loss_recon = criterion(u, k, f, u_recon, k_recon, f_recon, Z, device)

        f_recon = model.PDE_check(Z, f_x1, f_x2, device)
        loss_pde = torch.mean(f_recon ** 2)

        B = Z.size(0)
        H = Xi_bottom_t.size(0)

        x_k_bottom = Xi_bottom_t.unsqueeze(0).expand(B, H, 2)
        x_k_bottom1 = x_k_bottom[..., 0:1].clone().detach().requires_grad_(True)
        x_k_bottom2 = x_k_bottom[..., 1:2].clone().detach().requires_grad_(True)
        k_bottom = model.k_decoder(model.combine_xz(x_k_bottom1, x_k_bottom2, Z))

        x_u_bottom = Xi_bottom_t.unsqueeze(0).expand(B, H, 2)
        x_u_bottom1 = x_u_bottom[..., 0:1].clone().detach().requires_grad_(True)
        x_u_bottom2 = x_u_bottom[..., 1:2].clone().detach().requires_grad_(True)
        u_bottom = model.u_decoder(model.combine_xz(x_u_bottom1, x_u_bottom2, Z))

        x_k_top = Xi_top_t.unsqueeze(0).expand(B, H, 2)
        x_k_top1 = x_k_top[..., 0:1].clone().detach().requires_grad_(True)
        x_k_top2 = x_k_top[..., 1:2].clone().detach().requires_grad_(True)
        k_top = model.k_decoder(model.combine_xz(x_k_top1, x_k_top2, Z))

        x_u_top = Xi_top_t.unsqueeze(0).expand(B, H, 2)
        x_u_top1 = x_u_top[..., 0:1].clone().detach().requires_grad_(True)
        x_u_top2 = x_u_top[..., 1:2].clone().detach().requires_grad_(True)
        u_top = model.u_decoder(model.combine_xz(x_u_top1, x_u_top2, Z))

        flux_bottom, flux_top = neumann(x_u_bottom1, x_u_bottom2,x_u_top1, x_u_top2, u_bottom, k_bottom, u_top, k_top)
        loss_neumann = (flux_bottom ** 2).mean() + (flux_top ** 2).mean()

        loss = loss_recon + 1.0 * loss_neumann + 1.0 * loss_pde
        loss.backward()
        train_loss += loss.item()
        optimize_operator.step()
    return model, train_loss

u_data = np.load(file='../../data/u_channel_4096.npy')
k_data = np.load(file='../../data/a_channel_4096.npy')
f_data = np.load(file='../../data/f_channel_4096.npy')

u_test = np.load(file='../../data/u_channel_512.npy')
k_test = np.load(file='../../data/a_channel_512.npy')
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

Lx1 = 1.
Lx2 = 1.
mesh_size = args.mesh_size

mesh = Grid2D(nx=mesh_size, ny=mesh_size, dx=Lx1 / mesh_size, dy=Lx2 / mesh_size)
cellcenters = mesh.cellCenters.value.T

gridnum_list = [i for i in range(mesh_size * mesh_size)]
X1i_final = np.zeros((1, 1))
X2i_final = np.zeros((1, 1))

'''u左右'''
x_vals = cellcenters[:, 0]
x_min = x_vals.min()
x_max = x_vals.max()

tol = 1e-6
left_idx = np.where(np.isclose(x_vals, x_min, atol=tol))[0]
right_idx = np.where(np.isclose(x_vals, x_max, atol=tol))[0]

gridnum_sam_u = np.concatenate([left_idx, right_idx])
Xi_u = cellcenters[gridnum_sam_u, :].astype(np.float32)
u_coor = np.tile(Xi_u[None, :, :], (len(u_data), 1, 1))

'''u上下纽曼边界条件'''
y_vals = cellcenters[:, 1]
y_min, y_max = y_vals.min(), y_vals.max()
bottom_idx = np.where(np.isclose(y_vals, y_min, atol=tol))[0]
top_idx    = np.where(np.isclose(y_vals, y_max, atol=tol))[0]

Xi_bottom = cellcenters[bottom_idx, :].astype(np.float32)
Xi_bottom_t = torch.tensor(Xi_bottom, dtype=torch.float32, device=device)

Xi_top = cellcenters[top_idx, :].astype(np.float32)
Xi_top_t = torch.tensor(Xi_top, dtype=torch.float32, device=device)
# -------------------- k --------------------
num_points = int(np.sqrt(args.k_sensor))
x_idx = np.linspace(0, mesh_size-1, num_points, dtype=int)
y_idx = np.linspace(0, mesh_size-1, num_points, dtype=int)

grid_idx = []
for i in x_idx:
    for j in y_idx:
        grid_idx.append(i*mesh_size + j)
gridnum_sam_k = np.array(grid_idx)

Xi_k = cellcenters[gridnum_sam_k, :].astype(np.float32)
k_coor = np.tile(Xi_k[None, :, :], (len(k_data), 1, 1))
# -------------------- f --------------------
num_points = int(np.sqrt(args.f_sensor))
x_idx = np.linspace(0, mesh_size-1, num_points, dtype=int)
y_idx = np.linspace(0, mesh_size-1, num_points, dtype=int)

grid_idx = []
for i in x_idx:
    for j in y_idx:
        grid_idx.append(i*mesh_size + j)
gridnum_sam_f = np.array(grid_idx)

Xi_f = cellcenters[gridnum_sam_f, :].astype(np.float32)
f_coor = np.tile(Xi_f[None, :, :], (len(f_data), 1, 1))

k_training_data = k_data[0:args.data_size, gridnum_sam_k]
u_training_data = u_data[0:args.data_size, gridnum_sam_u]
f_training_data = f_data[0:args.data_size, gridnum_sam_f]

k_training_data = additive_gaussian_noise_measure(k_training_data,noise_scale=0.2, noise_scale_high=None,with_noise=False)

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

        if epoch % 1 == 0:
            print('epoch:', epoch)

            with torch.no_grad():
                z = torch.randn(512, args.latent_dim).to(device)

                grid = cellcenters.astype(np.float32)
                coordinate_2d = torch.tensor(grid, device=device)[None].repeat(512, 1, 1)
                x1 = coordinate_2d[..., 0:1]
                x2 = coordinate_2d[..., 1:2]

                u_recon = model.u_decoder(model.combine_xz(x1, x2, z)).view(512, mesh_size * mesh_size)
                k_recon = model.k_decoder(model.combine_xz(x1, x2, z)).view(512, mesh_size * mesh_size)

                u_recon1 = u_recon.detach().cpu().numpy()
                k_recon1 = k_recon.detach().cpu().numpy()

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

                if epoch % 1 == 0 or epoch == 0:
                    u_mean_error.append(mean_L2_error_u)
                    k_mean_error.append(mean_L2_error_k)
        time_start = time.time()
        model, train_loss = train(VAE_train_loader, model, optimize_operator, criterion, device)
        time_stop = time.time()
        print("loss:", train_loss)
        loss_history.append(train_loss)
        time_history.append(time_stop - time_start)
    '''np.save(f"results_2D/vae_u_mean_error.npy", u_mean_error)  
    np.save(f"results_2D/vae_k_mean_error.npy", k_mean_error)
    np.save(f"results_2D/loss.npy", loss_history)
    np.save(f"results_2D/u_recon.npy", u_recon1)
    np.save(f"results_2D/k_recon.npy", k_recon1)
    torch.save(model, f'results_2D/model_fhigh.pkl')
    print(f"time = {np.mean(time_history)}")
    print(f"Last ====== "
          f"u_mean_error = {np.mean(u_mean_error)}, u_std_error = {np.mean(u_std_error)},"
          f"k_mean_error = {np.mean(k_mean_error)}, k_std_error = {np.mean(k_std_error)}, time = {np.mean(time_history)}")
    torch.save(model, f"results_2D/vae.pth")'''
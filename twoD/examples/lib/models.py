__all__  = ['MMD_loss', 'PIVAE_SDE']

import torch
import torch.nn as nn
import numpy as np
from torch.autograd import Variable

class plainBlock(nn.Module):

    def __init__(self, width):
        super(plainBlock, self).__init__()
        self.fc1 = nn.Linear(width,width)
        # self.dropout = nn.Dropout(0.5)
    def forward(self, x):
        out = self.fc1(x)
        # out = self.dropout(out)
        out = torch.tanh(out)
        return out

def additive_gaussian_reparameterize(input, eps=None):
    if eps is None:
        eps = torch.randn_like(input)
    return eps * input

def uniform_reparameterize(input,eps=None):
    if eps is None:
        eps = torch.rand_like(input) * 2 - 1
    return  eps * input

class PIVAE_SDE(nn.Module):
    def __init__(self, latent_dim, u_data_dim, k_data_dim, f_data_dim, n_blocks, width, n_blocks1, width1, device):
        super(PIVAE_SDE, self).__init__()

        self.device = device

        self.u_data_dim = u_data_dim
        self.k_data_dim = k_data_dim
        self.f_data_dim = f_data_dim
        self.latent_dim = latent_dim

        self.encoder_blocks = nn.Sequential(*([plainBlock(width) for _ in range(n_blocks)]))
        self.encoder = nn.Sequential(nn.Linear(u_data_dim + k_data_dim + f_data_dim, width), self.encoder_blocks)
        self.encoder_mu = nn.Sequential(nn.Linear(width, latent_dim), nn.Tanh())
        self.encoder_logvar = nn.Sequential(nn.Linear(width, latent_dim))

        self.encoder_blocks1 = nn.Sequential(*([plainBlock(width1) for _ in range(n_blocks1)]))
        self.encoder1 = nn.Sequential(nn.Linear(k_data_dim, width1), self.encoder_blocks1)
        self.encoder_para = nn.Sequential(nn.Linear(width1, 1))

        self.u_decoder_blocks = nn.Sequential(*([plainBlock(width) for _ in range(n_blocks)]))
        self.u_decoder = nn.Sequential(nn.Linear(latent_dim + 2, width), nn.Tanh(), self.u_decoder_blocks,
                                       nn.Linear(width, 1))

        self.k_decoder_blocks = nn.Sequential(*([plainBlock(width) for _ in range(n_blocks)]))
        self.k_decoder = nn.Sequential(nn.Linear(latent_dim + 2, width), nn.Tanh(), self.k_decoder_blocks,
                                       nn.Linear(width, 1))

    def reparameterize(self, mu, logvar):
        std = torch.sqrt(torch.exp(logvar))
        eps = torch.randn_like(std).to(self.device)
        return mu + std * eps

    def combine_xz(self, x1, x2, z):
        z_expanded = z.unsqueeze(1).expand(-1, x1.size(1), -1)
        return torch.cat((x1, x2, z_expanded), dim=-1)


    def encode1(self, k):
        out = self.encoder1(k)
        logvar = self.encoder_para(out)
        #gaussian
        std = torch.sqrt(torch.exp(logvar))
        eps = torch.randn_like(k).to(self.device)
        n = std * eps

        #uniform
        '''eps = (torch.rand_like(k) * 2 - 1).to(self.device)
        n = logvar * eps'''

        #mixture
        '''alpha = self.encoder_alpha(out)
        eps1 = torch.randn(k.shape).to(self.device)  # 从高斯分布中生成 eps1
        eps2 = (torch.rand(k.shape).to(self.device) * 2) - 1  # 从均匀分布中生成 eps2
        # 获取 alpha 的各列
        alpha1 = alpha[:, 0].view(-1, 1)  # 形状 (1000, 1)
        alpha2 = alpha[:, 1].view(-1, 1)  # 形状 (1000, 1)
        #获取logvar的各列
        logvar1 = logvar[:, 0].view(-1, 1)
        logvar2 = logvar[:, 0].view(-1, 1)
        # 对 theta 的每一列进行加权计算
        n = (logvar1 * alpha1 * eps1) + (logvar2 * alpha2 * eps2)'''

        return n

    def encode(self, u, k, f):
        com = torch.cat((u, k, f), dim=1)
        out = self.encoder(com)
        mu = self.encoder_mu(out)
        logvar = self.encoder_logvar(out)
        Z = self.reparameterize(mu, logvar)

        return Z

    def funval_cal(self, z, u_x1, u_x2, k_x1, k_x2):
        u_recon = self.u_decoder(self.combine_xz(u_x1, u_x2, z)).view(-1, (u_x1*u_x2).size(1))
        k_recon = self.k_decoder(self.combine_xz(k_x1, k_x2, z)).view(-1, (k_x1*k_x2).size(1))
        return u_recon, k_recon

    def PDE_check(self, z, f_x1, f_x2, device):
        B, N, _ = f_x1.shape
        f_x1 = Variable(f_x1.view(f_x1.size(0), -1, 1).type(torch.FloatTensor), requires_grad=True).to(device)
        f_x2 = Variable(f_x2.view(f_x2.size(0), -1, 1).type(torch.FloatTensor), requires_grad=True).to(device)
        z_expanded = z.unsqueeze(1).expand(-1, f_x1.size(1), -1)

        inputs = torch.cat((f_x1, f_x2, z_expanded), dim=-1)

        u_var = self.u_decoder(inputs)
        k_var = self.k_decoder(inputs)


        du_dx1 = torch.autograd.grad(
            u_var, f_x1, grad_outputs=torch.ones_like(u_var), create_graph=True
        )[0]
        du_dx2 = torch.autograd.grad(
            u_var, f_x2, grad_outputs=torch.ones_like(u_var), create_graph=True
        )[0]

        flux_x1 = k_var * du_dx1
        flux_x2 = k_var * du_dx2

        dflux_dx1 = torch.autograd.grad(
            flux_x1, f_x1, grad_outputs=torch.ones_like(flux_x1), create_graph=True
        )[0]
        dflux_dx2 = torch.autograd.grad(
            flux_x2, f_x2, grad_outputs=torch.ones_like(flux_x2), create_graph=True
        )[0]

        f_recon = -(dflux_dx1 + dflux_dx2)
        f_recon = f_recon.view(B, N)

        return f_recon

    def forward(self, u, k, f, u_x1, u_x2, k_x1, k_x2, f_x1, f_x2):
        Z = self.encode(u, k, f)
        u_recon, k_recon = self.funval_cal(Z, u_x1, u_x2, k_x1, k_x2)
        f_recon = self.PDE_check(Z, f_x1, f_x2, self.device)
        n = self.encode1(k)

        return u_recon, k_recon, f_recon, n, Z

class MMD_loss(nn.Module):

    def __init__(self, kernel_mul=2.0, kernel_num=5):
        super(MMD_loss, self).__init__()

        self.kernel_num = kernel_num
        self.kernel_mul = kernel_mul
        self.fix_sigma = None
        return

    def guassian_kernel(self, source, target, kernel_mul=2.0, kernel_num=5, fix_sigma=None):
        n_samples = int(source.size()[0]) + int(target.size()[0])
        total = torch.cat([source, target], dim=0)

        total0 = total.unsqueeze(0).expand(int(total.size(0)), int(total.size(0)), int(total.size(1)))
        total1 = total.unsqueeze(1).expand(int(total.size(0)), int(total.size(0)), int(total.size(1)))
        L2_distance = ((total0 - total1) ** 2).sum(2)
        if fix_sigma:
            bandwidth = fix_sigma
        else:
            bandwidth = torch.sum(L2_distance.data) / (n_samples ** 2 - n_samples)
        bandwidth /= kernel_mul ** (kernel_num // 2)
        bandwidth_list = [bandwidth * (kernel_mul ** i) for i in range(kernel_num)]
        kernel_val = [torch.exp(-L2_distance / bandwidth_temp) for bandwidth_temp in bandwidth_list]
        return sum(kernel_val)

    def forward(self, source, target):
        batch_size = int(source.size()[0])
        kernels = self.guassian_kernel(source, target, kernel_mul=self.kernel_mul, kernel_num=self.kernel_num,
                                       fix_sigma=self.fix_sigma)
        XX = kernels[:batch_size, :batch_size]
        YY = kernels[batch_size:, batch_size:]
        XY = kernels[:batch_size, batch_size:]
        YX = kernels[batch_size:, :batch_size]
        loss = torch.mean(XX + YY - XY - YX)
        return loss
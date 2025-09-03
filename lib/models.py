__all__  = ['MMD_loss', 'PIVAE_SDE']

import torch
import torch.nn as nn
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

def exp_reparameterize(input, eps = None):
    if eps is None:
        eps = torch.rand_like(input)
    return -input * torch.log(1 - eps)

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
        self.u_decoder = nn.Sequential(nn.Linear(latent_dim + 1, width), nn.Tanh(), self.u_decoder_blocks,
                                       nn.Linear(width, 1))

        self.k_decoder_blocks = nn.Sequential(*([plainBlock(width) for _ in range(n_blocks)]))
        self.k_decoder = nn.Sequential(nn.Linear(latent_dim + 1, width), nn.Tanh(), self.k_decoder_blocks,
                                       nn.Linear(width, 1))


    def reparameterize(self, mu, logvar):
        std = torch.sqrt(torch.exp(logvar))
        eps = torch.randn_like(std).to(self.device)
        return mu + std * eps

    def combine_xz(self, x, z):
        x_new = x.view(-1, 1)
        z_new = torch.repeat_interleave(z, x.size(-1), dim=0)
        return torch.cat((x_new, z_new), 1)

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


    def funval_cal(self, z, u_coor, k_coor):
        u_recon = self.u_decoder(self.combine_xz(u_coor, z)).view(-1, u_coor.size(1))

        k_recon = self.k_decoder(self.combine_xz(k_coor, z)).view(-1, k_coor.size(1))
        return u_recon, k_recon


    def PDE_check(self, z, f_coor, device):
        x = Variable(f_coor.view(-1, 1).type(torch.FloatTensor), requires_grad=True).to(device)
        z_uk = torch.repeat_interleave(z, f_coor.size(1), dim=0)

        val_u = torch.cat((x, z_uk), 1)
        val_k = torch.cat((x, z_uk), 1)

        u_PDE = self.u_decoder(val_u)
        u_PDE_x = torch.autograd.grad(outputs=u_PDE, inputs=x, grad_outputs=torch.ones(u_PDE.size()).to(device),
                                      create_graph=True, only_inputs=True)[0]
        u_PDE_xx = torch.autograd.grad(outputs=u_PDE_x, inputs=x, grad_outputs=torch.ones(u_PDE_x.size()).to(device),
                                       create_graph=True, only_inputs=True)[0]
        k_PDE = self.k_decoder(val_k)
        k_PDE_x = torch.autograd.grad(outputs=k_PDE, inputs=x, grad_outputs=torch.ones(k_PDE.size()).to(device),
                                      create_graph=True, only_inputs=True)[0]
        f_recon = -0.1 * (k_PDE_x * u_PDE_x + k_PDE * u_PDE_xx).view(-1, f_coor.size(1))

        return f_recon

    def forward(self, u, k, f, u_coor, k_coor, f_coor):
        Z = self.encode(u, k, f)
        u_recon, k_recon = self.funval_cal(Z, u_coor, k_coor)
        f_recon = self.PDE_check(Z, f_coor, self.device)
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
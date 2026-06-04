import torch
import torch.nn as nn
import torch.nn.functional as F


def make_mlp(in_dim, out_dim, hidden_dims):
    dims = [in_dim] + list(hidden_dims)
    layers = []
    for i in range(len(dims) - 1):
        layers.append(nn.Linear(dims[i], dims[i + 1]))
        layers.append(nn.ReLU())
    layers.append(nn.Linear(dims[-1], out_dim))
    return nn.Sequential(*layers)


class DynamicsModel(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden_dims=(256, 256)):
        super().__init__()
        self.net = make_mlp(obs_dim + act_dim, obs_dim, hidden_dims)

    def forward(self, s, a):
        return self.net(torch.cat([s, a], dim=-1))


class InverseDynamicsModel(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden_dims=(256, 256)):
        super().__init__()
        self.net = make_mlp(obs_dim * 2, act_dim, hidden_dims)

    def forward(self, s, s2):
        return self.net(torch.cat([s, s2], dim=-1))


class RewardModel(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden_dims=(256, 256)):
        super().__init__()
        self.net = make_mlp(obs_dim * 2 + act_dim, 1, hidden_dims)

    def forward(self, s, a, s2):
        return self.net(torch.cat([s, a, s2], dim=-1))


class GaussianBehaviorModel(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden_dims=(256, 256)):
        super().__init__()
        self.backbone = make_mlp(obs_dim, hidden_dims[-1], hidden_dims[:-1] if len(hidden_dims) > 1 else [])
        self.mu = nn.Linear(hidden_dims[-1], act_dim)
        self.log_std = nn.Linear(hidden_dims[-1], act_dim)

    def forward(self, s):
        h = self.backbone(s)
        mu = self.mu(h)
        log_std = torch.clamp(self.log_std(h), -6.0, 2.0)
        return mu, log_std

    def nll(self, s, a):
        mu, log_std = self.forward(s)
        inv_var = torch.exp(-2.0 * log_std)
        nll = 0.5 * ((a - mu) ** 2) * inv_var + log_std + 0.5 * torch.log(torch.tensor(2.0 * 3.1415926535, device=a.device))
        return nll.mean()


class RepairPolicy(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden_dims=(512, 512)):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        in_dim = obs_dim + act_dim + 1 + obs_dim + 3 + 3
        out_dim = obs_dim + act_dim + 1 + obs_dim + 4
        self.net = make_mlp(in_dim, out_dim, hidden_dims)

    def forward(self, s, a, r, s2, score_sar, pred_mask_sar):
        x = torch.cat([s, a, r, s2, score_sar, pred_mask_sar], dim=-1)
        y = self.net(x)
        p = 0
        ds = y[:, p:p + self.obs_dim]
        p += self.obs_dim
        da = y[:, p:p + self.act_dim]
        p += self.act_dim
        dr = y[:, p:p + 1]
        p += 1
        ds2 = y[:, p:p + self.obs_dim]
        p += self.obs_dim
        g = torch.sigmoid(y[:, p:p + 4])
        gs, ga, gr, gs2 = g[:, 0:1], g[:, 1:2], g[:, 2:3], g[:, 3:4]
        s_hat = s + gs * ds
        a_hat = a + ga * da
        r_hat = r + gr * dr
        s2_hat = s2 + gs2 * ds2
        return {
            "s_hat": s_hat,
            "a_hat": a_hat,
            "r_hat": r_hat,
            "s2_hat": s2_hat,
            "gs": gs,
            "ga": ga,
            "gr": gr,
            "gs2": gs2,
            "ds": ds,
            "da": da,
            "dr": dr,
            "ds2": ds2,
        }


def mse(x, y):
    return F.mse_loss(x, y)

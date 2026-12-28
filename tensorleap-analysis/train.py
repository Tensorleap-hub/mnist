import argparse, copy, json, math, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

a = argparse.ArgumentParser()
a.add_argument('--name', required=True)
a.add_argument('--aug', type=int, default=1)
a.add_argument('--smooth', type=float, default=0.05)
a.add_argument('--ema', type=int, default=1)
a.add_argument('--dev', type=int, default=1)
a.add_argument('--epochs', type=int, default=30)
a.add_argument('--seed', type=int, default=0)
a.add_argument('--out', required=True)
a = a.parse_args()
torch.manual_seed(a.seed)
np.random.seed(a.seed)
D = 'mps'


class Net(nn.Module):
    def __init__(s):
        super().__init__()
        c = lambda i, o, k, st=1: nn.Conv2d(i, o, k, st)
        s.c = nn.ModuleList([c(1, 32, 3), c(32, 32, 3), c(32, 32, 5, 2), c(32, 64, 3), c(64, 64, 3), c(64, 64, 5, 2), c(64, 128, 4)])
        s.b = nn.ModuleList([nn.BatchNorm2d(n) for n in (32, 32, 32, 64, 64, 64, 128)])
        s.fc = nn.Linear(128, 10)

    def forward(s, x):
        for c, b in zip(s.c, s.b):
            if c.stride[0] == 2:
                x = F.pad(x, (1, 2, 1, 2))
            x = b(F.relu(c(x)))
        return s.fc(x.flatten(1))


def gauss(sig):
    r = torch.arange(-12, 13, dtype=torch.float32)
    k = torch.exp(-r ** 2 / (2 * sig ** 2))
    return (k / k.sum()).to(D)


K = gauss(5.0)


def augment(x):
    n = len(x)
    u = lambda lo, hi: torch.rand(n, device=D) * (hi - lo) + lo
    p = torch.rand(n, 1, 1, 1, device=D)
    w = torch.rand(n, 1, 1, 1, device=D) * 0.8
    thick = F.max_pool2d(x, 3, 1, 1)
    thin = -F.max_pool2d(-x, 3, 1, 1)
    x = torch.where(p < 0.2, x + w * (thick - x), torch.where(p < 0.4, x + w * (thin - x), x))
    r, sh, z1, z2 = u(-12, 12) * math.pi / 180, u(-0.2, 0.2), u(0.88, 1.12), u(0.88, 1.12)
    t = torch.stack([torch.stack([torch.cos(r) * z1, (sh - torch.sin(r)) * z1, u(-0.15, 0.15)], 1),
                     torch.stack([torch.sin(r) * z2, torch.cos(r) * z2, u(-0.15, 0.15)], 1)], 1)
    g = F.affine_grid(t, x.shape, align_corners=False)
    d = torch.rand(2 * n, 1, 28, 28, device=D) * 2 - 1
    d = F.conv2d(F.conv2d(d, K.view(1, 1, 1, -1), padding=(0, 12)), K.view(1, 1, -1, 1), padding=(12, 0))
    d = d.view(n, 2, 28, 28).permute(0, 2, 3, 1) * (u(0, 1).view(-1, 1, 1, 1) * 2.0)
    return F.grid_sample(x, g + d, align_corners=False)


z = np.load(os.path.expanduser('~/tensorleap/data/mnist/mnist.npz'))
X = torch.tensor(z['x_train'] / 255., dtype=torch.float32)[:, None]
Y = torch.tensor(z['y_train']).long()
perm = np.random.RandomState(123).permutation(60000)
dv, tr = (perm[:6000], perm[6000:]) if a.dev else (None, perm)
Xt, Yt = X[tr].to(D), Y[tr].to(D)
net = Net().to(D)
ema = copy.deepcopy(net).eval()
bs = 256
steps = len(tr) // bs
opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-2)
sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=steps * a.epochs)
t0 = time.time()
k = 0
for ep in range(a.epochs):
    net.train()
    o = torch.randperm(len(tr), device=D)
    for i in range(steps):
        j = o[i * bs:(i + 1) * bs]
        x = augment(Xt[j]) if a.aug else Xt[j]
        loss = F.cross_entropy(net(x), Yt[j], label_smoothing=a.smooth)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sch.step()
        k += 1
        m = min(0.999, k / (k + 10))
        with torch.no_grad():
            for q, w in zip(ema.state_dict().values(), net.state_dict().values()):
                q.lerp_(w, 1 - m) if q.is_floating_point() else q.copy_(w)
f = (ema if a.ema else net).eval()
r = dict(vars(a), seconds=round(time.time() - t0))
if a.dev:
    with torch.no_grad():
        p = F.softmax(f(X[dv].to(D)), 1).cpu()
    y = Y[dv]
    h = p.argmax(1)
    r.update(dev_errors=int((h != y).sum()), dev_n=6000, dev_loss=float(-torch.log(p[range(6000), y].clamp_min(1e-7)).mean()),
             dev_wrong3=int(((h == 3) & (y != 3)).sum()))
os.makedirs(a.out, exist_ok=True)
torch.save(f.cpu().state_dict(), f'{a.out}/{a.name}.pt')
json.dump(r, open(f'{a.out}/{a.name}.json', 'w'))
print(json.dumps(r))

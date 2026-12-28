import os, sys
import numpy as np
import torch
import torch.nn.functional as F
code = open(__file__.replace('fit_scale.py', 'train.py')).read()
ns = {}
exec("import torch\nimport torch.nn as nn\nimport torch.nn.functional as F\n" + code[code.index('class Net'):code.index('def gauss')], ns)
z = np.load(os.path.expanduser('~/tensorleap/data/mnist/mnist.npz'))
dv = np.random.RandomState(123).permutation(60000)[:6000]
x = torch.tensor(z['x_train'][dv] / 255., dtype=torch.float32)[:, None]
y = torch.tensor(z['y_train'][dv]).long()
L = []
for f in sys.argv[1:]:
    n = ns['Net']()
    n.load_state_dict(torch.load(f))
    with torch.no_grad():
        L.append(n.eval()(x))
S = np.arange(1, 6.01, 0.05)
c = np.array([[F.cross_entropy(l * s, y).item() for s in S] for l in L])
print('best per model', [round(S[r.argmin()], 2) for r in c], 'pooled', round(S[c.mean(0).argmin()], 2), 'loss', c.mean(0)[0].round(4), '->', c.mean(0).min().round(4))
s = S[c.mean(0).argmin()]
for l in L:
    for k in (1, s):
        p = F.softmax(l * k, 1); w = p.argmax(1) != y
        print(round(float(k), 2), 'errors', int(w.sum()), 'wrong & conf>.95', int((w & (p.max(1).values > .95)).sum()))

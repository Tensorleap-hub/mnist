import sys
import torch
import torch.nn as nn
sys.argv = [sys.argv[0]] + sys.argv[1:]
src, dst = sys.argv[1], sys.argv[2]
code = open(__file__.replace('export.py', 'train.py')).read()
ns = {}
exec("import torch\nimport torch.nn as nn\nimport torch.nn.functional as F\n" + code[code.index('class Net'):code.index('def gauss')], ns)
net = ns['Net']()
net.load_state_dict(torch.load(src))


class Wrap(nn.Module):
    def __init__(s, m):
        super().__init__()
        s.m = m

    def forward(s, image):
        return torch.softmax(s.m(image.permute(0, 3, 1, 2)), 1)


torch.onnx.export(Wrap(net).eval(), (torch.zeros(1, 28, 28, 1),), dst, input_names=['image'], output_names=['dense'],
                  dynamic_axes={'image': {0: 'batch'}, 'dense': {0: 'batch'}}, opset_version=13, dynamo=False)

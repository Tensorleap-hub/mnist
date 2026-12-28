import sys
import onnx
from onnx import numpy_helper
src, dst, k = sys.argv[1], sys.argv[2], float(sys.argv[3])
m = onnx.load(src)
g = [n for n in m.graph.node if n.op_type == 'Gemm']
assert len(g) == 1 and m.graph.node[-1].op_type == 'Softmax' and m.graph.node[-1].input[0] == g[0].output[0]
for t in m.graph.initializer:
    if t.name in g[0].input[1:]:
        t.CopyFrom(numpy_helper.from_array((numpy_helper.to_array(t) * k).astype('float32'), t.name))
onnx.checker.check_model(m)
onnx.save(m, dst)

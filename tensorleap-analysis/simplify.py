import sys
import numpy as np
import onnx
import onnxruntime as ort

src, dst = sys.argv[1:]
o = ort.SessionOptions()
o.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
o.optimized_model_filepath = dst
ort.InferenceSession(src, o, providers=['CPUExecutionProvider'])
m = onnx.load(dst)
keep = [x for x in m.opset_import if x.domain == '']
del m.opset_import[:]
m.opset_import.extend(keep)
onnx.save(m, dst)
onnx.checker.check_model(m)
print('ir', m.ir_version, 'opset', [(x.domain, x.version) for x in m.opset_import], [n.op_type for n in m.graph.node])
x = np.random.rand(8, 28, 28, 1).astype('float32')
r = lambda p, v: ort.InferenceSession(p, providers=['CPUExecutionProvider']).run(None, {'image': v})[0]
print('max diff vs export', abs(r(src, x) - r(dst, x)).max(), 'batch truth', abs(r(dst, x) - np.concatenate([r(dst, x[i:i + 1]) for i in range(8)])).max())

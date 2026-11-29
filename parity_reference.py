"""Run the exported ONNX model in Python on a fixed input, so the browser result can be compared with it."""
import json, sys
import numpy as np
import onnxruntime as ort

path = sys.argv[1] if len(sys.argv) > 1 else "model/exp-2.onnx"
n = 3 * 640 * 640
x = (((np.arange(n, dtype=np.int64) * 37 + 11) % 255) / 255).astype(np.float32).reshape(1, 3, 640, 640)
s = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
out = s.run(None, {s.get_inputs()[0].name: x})[0]
best = int(out[0, 4].argmax())
print(json.dumps({"shape": list(out.shape), "sum": float(out.sum()), "max_score": float(out[0, 4].max()), "argmax": best,
                  "box": [float(out[0, c, best]) for c in range(4)]}))

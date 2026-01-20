import torch
import onnxruntime as ort
import numpy as np
import time


providers = [
    ('CUDAExecutionProvider', {
        'device_id': 0,
        'arena_extend_strategy': 'kNextPowerOfTwo',
        'gpu_mem_limit': 2 * 1024 * 1024 * 1024,
        'cudnn_conv_algo_search': 'EXHAUSTIVE',         'do_copy_in_default_stream': True,
    })
]

sess = ort.InferenceSession("alexnet.onnx", providers=providers)


input_name = sess.get_inputs()[0].name
input_data = np.random.randn(1, 3, 224, 224).astype(np.float32)

for _ in range(100):
    sess.run(None, {input_name: input_data})

iters = 500
torch.cuda.synchronize() 
start = time.perf_counter() # perf_counter

for _ in range(iters):
    sess.run(None, {input_name: input_data})

torch.cuda.synchronize()
end = time.perf_counter()

avg_latency = (end - start) * 1000 / iters
print(f"平均延迟: {avg_latency:.3f} ms")
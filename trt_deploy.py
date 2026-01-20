import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit
import numpy as np
import time

# 核心设置
logger = trt.Logger(trt.Logger.WARNING)
builder = trt.Builder(logger)
network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
config = builder.create_builder_config()
parser = trt.OnnxParser(network, logger)

# 1. 解析ONNX
with open("alexnet.onnx", 'rb') as model:
    parser.parse(model.read())

# 2. 配置优化文件 (Dynamic Shapes)
profile = builder.create_optimization_profile()
profile.set_shape("input", (1, 3, 224, 224), (1, 3, 224, 224), (1, 3, 224, 224))
config.add_optimization_profile(profile)

if builder.platform_has_fast_fp16:
    config.set_flag(trt.BuilderFlag.FP16)

# 3. 构建引擎
plan = builder.build_serialized_network(network, config)
engine = trt.Runtime(logger).deserialize_cuda_engine(plan)
context = engine.create_execution_context()
context.set_input_shape("input", (1, 3, 224, 224))

# 4. 分配内存
stream = cuda.Stream()
bindings = []
inputs = []
outputs = []

for i in range(engine.num_io_tensors):
    name = engine.get_tensor_name(i)
    shape = engine.get_tensor_shape(name)
    dtype = trt.nptype(engine.get_tensor_dtype(name))
    
    host_mem = cuda.pagelocked_empty(trt.volume(shape), dtype)
    device_mem = cuda.mem_alloc(host_mem.nbytes)
    bindings.append(int(device_mem))
    
    if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
        # 生成随机输入数据
        np.copyto(host_mem, np.random.randn(*shape).astype(dtype).ravel())
        inputs.append({'host': host_mem, 'device': device_mem, 'name': name})
    else:
        outputs.append({'host': host_mem, 'device': device_mem, 'name': name})

# 设置绑定地址
for i in range(engine.num_io_tensors):
    context.set_tensor_address(engine.get_tensor_name(i), bindings[i])

# 5. 预热 (Warmup)
for _ in range(100):
    for inp in inputs:
        cuda.memcpy_htod_async(inp['device'], inp['host'], stream)
    context.execute_async_v3(stream_handle=stream.handle)
stream.synchronize()

# 6. 推理测试
iters = 500
stream.synchronize()
start = time.perf_counter()

for _ in range(iters):
    context.execute_async_v3(stream_handle=stream.handle)

stream.synchronize()
end = time.perf_counter()

avg_latency = (end - start) * 1000 / iters
print(f"平均延迟: {avg_latency:.3f} ms")

# AlexNet Model Deployment Performance Test

本项目旨在对比同一个 AlexNet 模型在三种不同部署方式下的性能表现：
1. **ONNX Runtime** (GPU)
2. **TensorRT** (FP16, Python API)
3. **Triton Inference Server** (Client-Server 模式)

## 环境依赖 (Prerequisites)

所有 Python 脚本建议在 Conda 环境中运行。

```bash
conda create -n torch python=3.10
conda activate torch
pip install torch torchvision numpy onnxruntime-gpu tensorrt pycuda tritonclient[http]
```

### Triton 特别说明
要运行 Triton 部署测试，**必须安装 Docker**。
脚本 `start_triton.sh` 会通过 Docker 启动 Triton Server。请确保你的系统已正确安装 Docker 和 Nvidia Container Toolkit。

## 运行测试

所有测试统一使用以下参数：
- Input Shape: `[1, 3, 224, 224]`
- Warmup: 100 iters
- Benchmark: 500 iters

### 1. ONNX Runtime 部署
```bash
python onnxdeploy.py
```

### 2. TensorRT 部署 (最快)
使用 TensorRT Python API 直接构建 FP16 引擎并推理。
```bash
python trt_deploy.py
```

### 3. Triton Inference Server 部署
Triton 测试需要两个终端。

**终端 1 (启动服务器):**
```bash
# 自动创建模型仓库并配置
python create_triton_repo.py

# 启动服务器 (需要 Docker)
bash start_triton.sh
```
等待直到看到日志显示 `Started HTTPService at 0.0.0.0:8000`。

**终端 2 (运行客户端):**
```bash
python triton_deploy.py
```
这会测试通过 HTTP 协议请求 localhost:8000 的端到端延迟。

## 结果示例
- ONNX Runtime: ~1.5 - 1.6 ms
- TensorRT (FP16): ~0.6 ms (性能提升显著)
- Triton: 取决于网络开销，通常略高于 TensorRT 本地推理。

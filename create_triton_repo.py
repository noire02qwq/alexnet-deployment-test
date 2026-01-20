import os
import shutil

repo_dir = "triton_model_repository"
model_name = "alexnet"
version = "1"

# Create directories
model_dir = os.path.join(repo_dir, model_name)
version_dir = os.path.join(model_dir, version)
os.makedirs(version_dir, exist_ok=True)

# Copy ONNX model
src_model = "alexnet.onnx"
dst_model = os.path.join(version_dir, "model.onnx")

if os.path.exists(src_model):
    shutil.copy2(src_model, dst_model)
    print(f"Copied {src_model} to {dst_model}")
else:
    print(f"Error: {src_model} not found!")

# Create config.pbtxt
config_content = """name: "alexnet"
platform: "onnxruntime_onnx"
max_batch_size: 0
input [
  {
    name: "input"
    data_type: TYPE_FP32
    dims: [ 1, 3, 224, 224 ]
  }
]
output [
  {
    name: "output"
    data_type: TYPE_FP32
    dims: [ 1, 1000 ]
  }
]
"""

config_path = os.path.join(model_dir, "config.pbtxt")
with open(config_path, "w") as f:
    f.write(config_content)
print(f"Created {config_path}")

print("Triton model repository setup complete.")

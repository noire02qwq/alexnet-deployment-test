import tritonclient.http as httpclient
import numpy as np
import time
import sys

def main():
    url = "localhost:8000"
    model_name = "alexnet"
    input_name = "input"
    output_name = "output"
    
    try:
        triton_client = httpclient.InferenceServerClient(url=url, verbose=False)
    except Exception as e:
        print("channel creation failed: " + str(e))
        sys.exit(1)

    if not triton_client.is_server_live():
        print("FAILED : is_server_live")
        sys.exit(1)

    if not triton_client.is_model_ready(model_name):
        print("FAILED : is_model_ready")
        sys.exit(1)

    # Inputs
    inputs = []
    input_data = np.random.randn(1, 3, 224, 224).astype(np.float32)
    inputs.append(httpclient.InferInput(input_name, [1, 3, 224, 224], "FP32"))
    inputs[0].set_data_from_numpy(input_data)

    # Outputs
    outputs = []
    outputs.append(httpclient.InferRequestedOutput(output_name))

    # Warmup
    print("Warming up (100 iters)...")
    for _ in range(100):
        triton_client.infer(model_name=model_name, inputs=inputs, outputs=outputs)

    # Benchmark
    iters = 500
    print(f"Running benchmark ({iters} iters)...")
    
    start = time.perf_counter()
    for _ in range(iters):
        triton_client.infer(model_name=model_name, inputs=inputs, outputs=outputs)
    end = time.perf_counter()

    avg_latency = (end - start) * 1000 / iters
    print(f"平均延迟: {avg_latency:.3f} ms")

if __name__ == "__main__":
    main()

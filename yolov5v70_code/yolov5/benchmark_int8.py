import os
import sys

# ── 在 import onnxruntime 之前，把 PyTorch 的 cuDNN DLL 目录加入搜索路径 ──
# onnxruntime_providers_cuda.dll 依赖 cudnn64_9.dll 等，这些 DLL 只在 torch/lib 下
_torch_lib = None
try:
    import torch
    _torch_lib = os.path.join(os.path.dirname(torch.__file__), "lib")
    if sys.platform == "win32" and os.path.isdir(_torch_lib):
        os.add_dll_directory(_torch_lib)
        print(f"[DLL] 已添加 cuDNN 搜索路径: {_torch_lib}")
except Exception as _e:
    print(f"[DLL] 警告: 无法自动添加 cuDNN 路径 ({_e})，如果 CUDA 加载失败请手动将 torch/lib 加入系统 PATH")

import onnxruntime as ort
import numpy as np
import time
import argparse

def benchmark(model_path, num_iters=300, warmup=50, use_gpu=True):
    # 检测可用的 Provider
    available = ort.get_available_providers()
    print(f"系统可用 Providers: {available}")

    if use_gpu and "CUDAExecutionProvider" in available:
        providers = [
            ("CUDAExecutionProvider", {
                "device_id": 0,
                "arena_extend_strategy": "kNextPowerOfTwo",
                "gpu_mem_limit": 4 * 1024 * 1024 * 1024,  # 4 GB
                "cudnn_conv_algo_search": "EXHAUSTIVE",
                "do_copy_in_default_stream": True,
            }),
            "CPUExecutionProvider",
        ]
        print("已选择 CUDAExecutionProvider（GPU）")
    else:
        providers = ["CPUExecutionProvider"]
        if use_gpu:
            print("⚠️  CUDAExecutionProvider 不可用，回退到 CPU")
            print(f"    当前可用: {available}")
            print("    请确认: 1) onnxruntime-gpu 已正确安装  2) CUDA/cuDNN 版本匹配")
        else:
            print("已选择 CPUExecutionProvider（CPU）")

    # 加载模型，显式指定 providers
    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(model_path, sess_options=sess_options, providers=providers)

    input_info = session.get_inputs()[0]
    input_name = input_info.name
    input_shape = input_info.shape

    # 确定batch_size=1的输入shape
    shape = []
    for dim in input_shape:
        if isinstance(dim, int):
            shape.append(dim)
        else:
            shape.append(1 if len(shape) == 0 else 640)
    shape[0] = 1

    dummy_input = np.random.randn(*shape).astype(np.float32)

    print(f"模型: {model_path}")
    print(f"输入: {input_name} {shape}")
    print(f"实际使用 Provider: {session.get_providers()}")

    # Warmup
    print(f"预热 {warmup} 次...")
    for _ in range(warmup):
        session.run(None, {input_name: dummy_input})

    # 正式测试
    latencies = []
    print(f"测试 {num_iters} 次...")
    for i in range(num_iters):
        start = time.perf_counter()
        session.run(None, {input_name: dummy_input})
        end = time.perf_counter()
        latencies.append((end - start) * 1000)

    # 统计
    latencies = np.array(latencies)
    print("\n" + "=" * 50)
    print(f"INT8 YOLOv5s 推理性能 (batch_size=1)")
    print("=" * 50)
    print(f"输入尺寸: {shape}")
    print(f"测试次数: {num_iters}")
    print(f"Provider: {session.get_providers()}")
    print(f"平均推理时延: {np.mean(latencies):.2f} ms")
    print(f"标准差: {np.std(latencies):.2f} ms")
    print(f"最小值: {np.min(latencies):.2f} ms")
    print(f"最大值: {np.max(latencies):.2f} ms")
    print(f"P50: {np.percentile(latencies, 50):.2f} ms")
    print(f"P95: {np.percentile(latencies, 95):.2f} ms")
    print(f"P99: {np.percentile(latencies, 99):.2f} ms")
    print(f"FPS: {1000.0 / np.mean(latencies):.2f}")
    print("=" * 50)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="best_int8_real_1778402376992_0_d9fj.onnx")
    parser.add_argument("--iters", type=int, default=300)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--cpu", action="store_true", help="强制使用 CPU（默认优先 GPU）")
    args = parser.parse_args()
    benchmark(args.model, args.iters, args.warmup, use_gpu=not args.cpu)

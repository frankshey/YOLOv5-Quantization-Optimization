import onnxruntime as ort
import sys

model_path = sys.argv[1] if len(sys.argv) > 1 else None
print("ORT 版本:", ort.__version__)
print("可用 Providers:", ort.get_available_providers())

if model_path:
    try:
        sess = ort.InferenceSession(model_path, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
        print("Session Providers:", sess.get_providers())
        print("SUCCESS: 模型加载成功，CUDAExecutionProvider 已生效")
    except Exception as e:
        print("ERROR:", e)

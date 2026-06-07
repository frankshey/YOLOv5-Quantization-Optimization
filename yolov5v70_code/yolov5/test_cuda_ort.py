import os, sys
import torch
lib = os.path.join(os.path.dirname(torch.__file__), "lib")
os.add_dll_directory(lib)
print("[DLL] 已添加:", lib)

import onnxruntime as ort
print("ORT 版本:", ort.__version__)
print("可用 Providers:", ort.get_available_providers())

model_path = "E:/YoloV5_Code/kudos_yolov5_knowledge_distillation-master/runs/train/exp80_100epoch2/weights/best_int8_real.onnx"
try:
    sess = ort.InferenceSession(model_path, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    print("Session 实际 Provider:", sess.get_providers())
    if "CUDAExecutionProvider" in sess.get_providers():
        print("SUCCESS: GPU 推理已启用!")
    else:
        print("WARN: 仍在使用 CPU")
except Exception as e:
    print("ERROR:", e)

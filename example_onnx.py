import onnxruntime as ort
import numpy as np

policy_path = "/home/wby/PBHC/example/pretrained_horse_stance_pose/exported/model_50000.onnx"
session = ort.InferenceSession(policy_path, providers=['CPUExecutionProvider'])

for x in session.get_inputs():
    print("input:", x.name, x.shape, x.type)

for y in session.get_outputs():
    print("output:", y.name, y.shape, y.type)


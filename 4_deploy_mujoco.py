# 准备动作和策略

import onnxruntime as ort
import numpy as np
import pickle
import joblib
import time
from scipy.spatial.transform import Rotation as R

from g1_policy_config import action_scale
from g1_policy_config import decimation
from g1_policy_config import dof_init_pose
from g1_policy_config import policy_dt
from g1_policy_config import policy_kd
from g1_policy_config import policy_kp
from g1_policy_config import sim_dt
from g1_policy_config import torque_limit

policy_path = "/home/wby/PBHC/example/pretrained_horse_stance_pose/exported/model_50000.onnx"
motion_path = "/home/wby/PBHC/example/motion_data/Horse-stance_pose.pkl"

## 加载策略
session = ort.InferenceSession(policy_path, providers=['CPUExecutionProvider'])
input_name = session.get_inputs()[0].name

def load_motion(path):
    if path.endswith(".npz") or path.endswith(".npy"):
        return np.load(path, allow_pickle=True)

    try:
        return joblib.load(path)
    except Exception:
        with open(path, "rb") as f:
            return pickle.load(f)


## 加载动作
motion_data = load_motion(motion_path)
print(type(motion_data))
print(motion_data.keys() if hasattr(motion_data, "keys") else "motion data has no keys")
md = motion_data['/home/bai/ASAP/SharedMotions/fightAndSports1_subject4_150_300_cont_mask_inter0.5']

dof = md['dof']
fps = md['fps']

kp = policy_kp
kd = policy_kd
tau_limit = torque_limit
motion_len = len(dof) / fps

act = np.zeros(23, dtype=np.float32)
old_act = np.zeros(23, dtype=np.float32)
hist = {
    "actions": np.zeros((4, 23), dtype=np.float32),
    "base_ang_vel": np.zeros((4, 3), dtype=np.float32),
    "dof_pos": np.zeros((4, 23), dtype=np.float32),
    "dof_vel": np.zeros((4, 23), dtype=np.float32),
    "projected_gravity": np.zeros((4, 3), dtype=np.float32),
    "ref_motion_phase": np.zeros((4, 1), dtype=np.float32),
}


def push_history(key, value):
    hist[key][1:] = hist[key][:-1].copy()
    hist[key][0] = value


def make_actor_obs(q, dq, quat_xyzw, omega, action, phase):
    projected_gravity = R.from_quat(quat_xyzw).apply(
        np.array([0.0, 0.0, -1.0], dtype=np.float32),
        inverse=True,
    ).astype(np.float32)
    cur = {
        "actions": action.astype(np.float32),
        "base_ang_vel": (omega * 0.25).astype(np.float32),
        "dof_pos": (q - dof_init_pose).astype(np.float32),
        "dof_vel": (dq * 0.05).astype(np.float32),
        "projected_gravity": projected_gravity,
        "ref_motion_phase": np.array([phase], dtype=np.float32),
    }

    history_actor = np.concatenate([
        hist["actions"].reshape(-1),
        hist["base_ang_vel"].reshape(-1),
        hist["dof_pos"].reshape(-1),
        hist["dof_vel"].reshape(-1),
        hist["projected_gravity"].reshape(-1),
        hist["ref_motion_phase"].reshape(-1),
    ]).astype(np.float32)

    obs = np.concatenate([
        cur["actions"],
        cur["base_ang_vel"],
        cur["dof_pos"],
        cur["dof_vel"],
        history_actor,
        cur["projected_gravity"],
        cur["ref_motion_phase"],
    ]).astype(np.float32)

    return np.clip(obs, -100.0, 100.0).reshape(1, -1), cur


def get_state(data):
    q = data.qpos[7:7+23].astype(np.float32)
    dq = data.qvel[6:6+23].astype(np.float32)
    quat_xyzw = data.qpos[3:7][[1, 2, 3, 0]].astype(np.float32)
    omega = data.qvel[3:6].astype(np.float32)
    return q, dq, quat_xyzw, omega

# 仿真环境

# policy rate = 50 hz
# sim rate = 500 hz

import time

import mujoco
import mujoco.viewer

import numpy as np

g1_xml_path = "/home/wby/PBHC/description/robots/g1/g1_23dof_lock_wrist_rev_2.xml"

model = mujoco.MjModel.from_xml_path(g1_xml_path)
data = mujoco.MjData(model)
model.opt.timestep = sim_dt

data.qpos[:3] = np.array([0.0, 0.0, 0.8])
data.qpos[3:7] = np.array([1.0, 0.0, 0.0, 0.0])
data.qpos[7:7+23] = dof_init_pose
data.qvel[:] = 0.0
mujoco.mj_forward(model, data)
q, dq, quat_xyzw, omega = get_state(data)
_, cur_obs = make_actor_obs(q, dq, quat_xyzw, omega, act, 0.0)
for key, value in cur_obs.items():
    push_history(key, value)

with mujoco.viewer.launch_passive(model, data) as viewer:
    start = time.time()
    timer = 0
    while viewer.is_running() and time.time() -start < 3000:
        step_start = time.time()

        # 控制量加入 data.ctrl
        # 定义在 xml 的 actuator 中
        # 位置控制

        q, dq, quat_xyzw, omega = get_state(data)
        phase = timer * policy_dt / motion_len
        if phase > 1.0:
            print("end")
            break

        obs, cur_obs = make_actor_obs(q, dq, quat_xyzw, omega, act, phase)
        for key, value in cur_obs.items():
            push_history(key, value)

        action = session.run(None, {input_name: obs})[0][0].astype(np.float32)
        action = np.clip(action, -100.0, 100.0)

        if timer < 10:
            old_act = old_act * 0.9 + action * 0.1
            action = old_act.copy()

        q_des = action * action_scale + dof_init_pose
        act = action.copy()
        timer += 1

        for _ in range(decimation):
            q, dq, _, _ = get_state(data)
            tau = kp * (q_des - q) - kd * dq
            data.ctrl[:23] = np.clip(tau, -tau_limit, tau_limit)
            mujoco.mj_step(model, data)



        with viewer.lock():
            viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = int(data.time % 2) # toggle contact points on/off every second
            
            viewer.opt.frame = mujoco.mjtFrame.mjFRAME_BODY
            viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = 1

        viewer.sync()

        time_until_next_step = policy_dt - (time.time() - step_start)
        if time_until_next_step > 0:
            time.sleep(time_until_next_step)

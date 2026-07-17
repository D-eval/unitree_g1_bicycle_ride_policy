import time
import threading

import joblib
import mujoco
import mujoco.viewer
import numpy as np
import onnxruntime as ort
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
g1_xml_path = "/home/wby/PBHC/description/robots/g1/g1_23dof_lock_wrist_rev_2.xml"

session = ort.InferenceSession(policy_path, providers=["CPUExecutionProvider"])
input_name = session.get_inputs()[0].name
prepare_duration = 5.0


def load_motion_len(path):
    motion_data = joblib.load(path)
    md = motion_data[next(iter(motion_data))]
    return len(md["dof"]) / md["fps"]


motion_len = load_motion_len(motion_path)

act = np.zeros(23, dtype=np.float32)
old_act = np.zeros(23, dtype=np.float32)
policy_call_count = 0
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


def reset_policy_state(data):
    act[:] = 0.0
    old_act[:] = 0.0
    for value in hist.values():
        value[:] = 0.0

    q, dq, quat_xyzw, omega = get_state(data)
    _, cur_obs = make_actor_obs(q, dq, quat_xyzw, omega, act, 0.0)
    for key, value in cur_obs.items():
        push_history(key, value)


def get_state(data):
    q = data.qpos[7:7 + 23].astype(np.float32)
    dq = data.qvel[6:6 + 23].astype(np.float32)
    quat_xyzw = data.qpos[3:7][[1, 2, 3, 0]].astype(np.float32)
    omega = data.qvel[3:6].astype(np.float32)
    return q, dq, quat_xyzw, omega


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


def policy_target_q(q, dq, quat_xyzw, omega, phase, smooth_timer):
    global policy_call_count
    policy_call_count += 1
    obs, cur_obs = make_actor_obs(q, dq, quat_xyzw, omega, act, phase)
    for key, value in cur_obs.items():
        push_history(key, value)

    action = session.run(None, {input_name: obs})[0][0].astype(np.float32)
    action = np.clip(action, -100.0, 100.0)
    if smooth_timer < 10:
        old_act[:] = old_act * 0.9 + action * 0.1
        action = old_act.copy()

    act[:] = action
    return action * action_scale + dof_init_pose, action


model = mujoco.MjModel.from_xml_path(g1_xml_path)
data = mujoco.MjData(model)
model.opt.timestep = sim_dt

data.qpos[:3] = np.array([0.0, 0.0, 0.8])
data.qpos[3:7] = np.array([1.0, 0.0, 0.0, 0.0])
data.qpos[7:7 + 23] = dof_init_pose
data.qvel[:] = 0.0
mujoco.mj_forward(model, data)
start_dof_q = data.qpos[7:7 + 23].astype(np.float32).copy()

reset_policy_state(data)

input("Press Enter to start 5s init interpolation in MuJoCo...")

prepared_event = threading.Event()
phase0_event = threading.Event()
rollout_event = threading.Event()


def input_worker():
    prepared_event.wait()
    input("Stage 1 done. Put down the rope, then press Enter to apply phase=0 policy...")
    reset_policy_state(data)
    phase0_event.set()
    input("Phase=0 policy enabled. Remove the rope, then press Enter to start phase rollout...")
    reset_policy_state(data)
    rollout_event.set()


threading.Thread(target=input_worker, daemon=True).start()

with mujoco.viewer.launch_passive(model, data) as viewer:
    start = time.time()
    policy_timer = 0
    smooth_timer = 0
    last_print = start
    last_stage = None

    while viewer.is_running() and time.time() - start < 3000:
        step_start = time.time()
        elapsed = step_start - start

        q, dq, quat_xyzw, omega = get_state(data)
        if elapsed < prepare_duration:
            stage = "init_no_policy"
            ratio = np.clip(elapsed / prepare_duration, 0.0, 1.0)
            q_des = (1.0 - ratio) * start_dof_q + ratio * dof_init_pose
            action = act.copy()
        elif not phase0_event.is_set():
            stage = "hold_init_no_policy"
            prepared_event.set()
            q_des = dof_init_pose.copy()
            action = act.copy()
        elif not rollout_event.is_set():
            stage = "phase0_policy"
            q_des, action = policy_target_q(q, dq, quat_xyzw, omega, phase=0.0, smooth_timer=smooth_timer)
            smooth_timer += 1
        else:
            stage = "rollout_policy"
            phase = min(policy_timer * policy_dt / motion_len, 1.0)
            q_des, action = policy_target_q(q, dq, quat_xyzw, omega, phase=phase, smooth_timer=smooth_timer)
            smooth_timer += 1
            if phase < 1.0:
                policy_timer += 1

        if stage != last_stage:
            print(f"stage -> {stage}, policy_call_count={policy_call_count}")
            last_stage = stage

        for _ in range(decimation):
            q, dq, _, _ = get_state(data)
            tau = policy_kp * (q_des - q) - policy_kd * dq
            data.ctrl[:23] = np.clip(tau, -torque_limit, torque_limit)
            mujoco.mj_step(model, data)

        now = time.time()
        if now - last_print > 0.5:
            q, dq, _, _ = get_state(data)
            print(
                "staged mujoco",
                f"t={data.time:.2f}",
                f"stage={stage}",
                f"phase={min(policy_timer * policy_dt / motion_len, 1.0):.3f}",
                f"policy_calls={policy_call_count}",
                f"z={data.qpos[2]:.3f}",
                f"|action|max={np.max(np.abs(action)):.3f}",
                f"|q_des-q|={np.linalg.norm(q_des - q):.3f}",
                f"|dq|={np.linalg.norm(dq):.3f}",
            )
            last_print = now

        with viewer.lock():
            viewer.opt.frame = mujoco.mjtFrame.mjFRAME_BODY
            viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = 1

        viewer.sync()

        time_until_next_step = policy_dt - (time.time() - step_start)
        if time_until_next_step > 0:
            time.sleep(time_until_next_step)

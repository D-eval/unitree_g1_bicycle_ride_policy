# python /home/wby/start_g1_imitation/5_deploy_real.py enp3s0
import sys
import time

import joblib
import numpy as np
import onnxruntime as ort
from scipy.spatial.transform import Rotation as R

from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient
from unitree_sdk2py.core.channel import ChannelFactoryInitialize
from unitree_sdk2py.core.channel import ChannelPublisher
from unitree_sdk2py.core.channel import ChannelSubscriber
from unitree_sdk2py.g1.loco.g1_loco_client import LocoClient
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_
from unitree_sdk2py.utils.crc import CRC
from unitree_sdk2py.utils.thread import RecurrentThread

from g1_policy_config import G1_NUM_MOTOR
from g1_policy_config import POLICY_NUM_DOF
from g1_policy_config import POLICY_TO_MOTOR
from g1_policy_config import WRIST_MOTORS
from g1_policy_config import action_scale
from g1_policy_config import dof_init_pose
from g1_policy_config import dof_lower
from g1_policy_config import dof_upper
from g1_policy_config import motor_kd
from g1_policy_config import motor_kp
from g1_policy_config import policy_dt


policy_path = "/home/wby/PBHC/example/pretrained_horse_stance_pose/exported/model_50000.onnx"
motion_path = "/home/wby/PBHC/example/motion_data/Horse-stance_pose.pkl"
BYPASS_POLICY = "--bypass-policy" in sys.argv
STAND_MSC_MODES = ("normal", "ai", "advanced")


class Mode:
    PR = 0
    AB = 1


Kp = motor_kp
Kd = motor_kd


def load_motion_len(path):
    motion_data = joblib.load(path)
    md = motion_data[next(iter(motion_data))]
    return len(md["dof"]) / md["fps"]


def quat_wxyz_to_xyzw(quat_wxyz):
    q = np.asarray(quat_wxyz, dtype=np.float32)
    if np.linalg.norm(q) < 1e-6:
        return R.from_euler("xyz", [0.0, 0.0, 0.0]).as_quat().astype(np.float32)
    q = q / np.linalg.norm(q)
    return q[[1, 2, 3, 0]].astype(np.float32)


class RealPolicyRunner:
    def __init__(self):
        self.control_dt_ = policy_dt
        self.prepare_duration_ = 0
        self.time_ = 0.0
        self.timer = 0
        self.standing_locked = False
        self.policy_enabled = False
        self.low_level_control_enabled = True
        self.last_debug_time = 0.0
        self.mode_machine_ = 0
        self.update_mode_machine_ = False
        self.low_state = None
        self.low_cmd = unitree_hg_msg_dds__LowCmd_()
        self.crc = CRC()

        self.session = ort.InferenceSession(policy_path, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.motion_len = load_motion_len(motion_path)

        self.act = np.zeros(POLICY_NUM_DOF, dtype=np.float32)
        self.old_act = np.zeros(POLICY_NUM_DOF, dtype=np.float32)
        self.hist = {
            "actions": np.zeros((4, 23), dtype=np.float32),
            "base_ang_vel": np.zeros((4, 3), dtype=np.float32),
            "dof_pos": np.zeros((4, 23), dtype=np.float32),
            "dof_vel": np.zeros((4, 23), dtype=np.float32),
            "projected_gravity": np.zeros((4, 3), dtype=np.float32),
            "ref_motion_phase": np.zeros((4, 1), dtype=np.float32),
        }

        self.start_motor_q = np.zeros(G1_NUM_MOTOR, dtype=np.float32)
        self.hold_motor_q = np.zeros(G1_NUM_MOTOR, dtype=np.float32)
        self.init_motor_q = np.zeros(G1_NUM_MOTOR, dtype=np.float32)
        self.init_motor_q[POLICY_TO_MOTOR] = dof_init_pose

    def Init(self):
        self.lowcmd_publisher_ = ChannelPublisher("rt/lowcmd", LowCmd_)
        self.lowcmd_publisher_.Init()

        self.lowstate_subscriber = ChannelSubscriber("rt/lowstate", LowState_)
        self.lowstate_subscriber.Init(self.LowStateHandler, 10)

        self.msc = MotionSwitcherClient()
        self.msc.SetTimeout(5.0)
        self.msc.Init()
        self.loco_client = LocoClient()
        self.loco_client.SetTimeout(10.0)
        self.loco_client.Init()

    def Start(self):
        self.lowCmdWriteThreadPtr = RecurrentThread(
            interval=self.control_dt_, target=self.LowCmdWrite, name="control"
        )
        while not self.update_mode_machine_:
            time.sleep(0.1)

        self.start_motor_q[:] = self.read_all_motor_q()
        self.hold_motor_q[:] = self.start_motor_q
        self.init_motor_q[WRIST_MOTORS] = self.start_motor_q[WRIST_MOTORS]
        self.push_initial_history()
        self.lowCmdWriteThreadPtr.Start()
        time.sleep(0.2)

        status, result = self.msc.CheckMode()
        while result["name"]:
            self.msc.ReleaseMode()
            status, result = self.msc.CheckMode()
            time.sleep(0.2)

    def WaitUntilPrepared(self):
        while self.time_ < self.prepare_duration_:
            time.sleep(0.1)

    def LowStateHandler(self, msg: LowState_):
        self.low_state = msg
        if not self.update_mode_machine_:
            self.mode_machine_ = self.low_state.mode_machine
            self.update_mode_machine_ = True

    def read_all_motor_q(self):
        return np.array([self.low_state.motor_state[i].q for i in range(G1_NUM_MOTOR)], dtype=np.float32)

    def read_policy_state(self):
        q = np.array([self.low_state.motor_state[i].q for i in POLICY_TO_MOTOR], dtype=np.float32)
        dq = np.array([self.low_state.motor_state[i].dq for i in POLICY_TO_MOTOR], dtype=np.float32)
        quat_xyzw = quat_wxyz_to_xyzw(self.low_state.imu_state.quaternion)
        omega = np.asarray(self.low_state.imu_state.gyroscope, dtype=np.float32)
        return q, dq, quat_xyzw, omega

    def push_history(self, key, value):
        self.hist[key][1:] = self.hist[key][:-1].copy()
        self.hist[key][0] = value

    def make_actor_obs(self, q, dq, quat_xyzw, omega, phase):
        projected_gravity = R.from_quat(quat_xyzw).apply(
            np.array([0.0, 0.0, -1.0], dtype=np.float32), inverse=True
        ).astype(np.float32)
        cur = {
            "actions": self.act.astype(np.float32),
            "base_ang_vel": (omega * 0.25).astype(np.float32),
            "dof_pos": (q - dof_init_pose).astype(np.float32),
            "dof_vel": (dq * 0.05).astype(np.float32),
            "projected_gravity": projected_gravity,
            "ref_motion_phase": np.array([phase], dtype=np.float32),
        }
        history_actor = np.concatenate([
            self.hist["actions"].reshape(-1),
            self.hist["base_ang_vel"].reshape(-1),
            self.hist["dof_pos"].reshape(-1),
            self.hist["dof_vel"].reshape(-1),
            self.hist["projected_gravity"].reshape(-1),
            self.hist["ref_motion_phase"].reshape(-1),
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

    def push_initial_history(self):
        q, dq, quat_xyzw, omega = self.read_policy_state()
        _, cur_obs = self.make_actor_obs(q, dq, quat_xyzw, omega, 0.0)
        for key, value in cur_obs.items():
            self.push_history(key, value)

    def fill_position_cmd(self, q_des_29):
        self.low_cmd.mode_pr = Mode.PR
        self.low_cmd.mode_machine = self.mode_machine_
        for i in range(G1_NUM_MOTOR):
            self.low_cmd.motor_cmd[i].mode = 1
            self.low_cmd.motor_cmd[i].tau = 0.0
            self.low_cmd.motor_cmd[i].q = float(q_des_29[i])
            self.low_cmd.motor_cmd[i].dq = 0.0
            self.low_cmd.motor_cmd[i].kp = float(Kp[i])
            self.low_cmd.motor_cmd[i].kd = float(Kd[i])

    def policy_target_q23(self, phase, advance_timer):
        q, dq, quat_xyzw, omega = self.read_policy_state()
        if BYPASS_POLICY:
            self.act[:] = 0.0
            if advance_timer:
                self.timer += 1
            return dof_init_pose.copy()

        obs, cur_obs = self.make_actor_obs(q, dq, quat_xyzw, omega, phase)
        for key, value in cur_obs.items():
            self.push_history(key, value)

        action = self.session.run(None, {self.input_name: obs})[0][0].astype(np.float32)
        action = np.clip(action, -100.0, 100.0)
        if self.timer < 10:
            self.old_act = self.old_act * 0.9 + action * 0.1
            action = self.old_act.copy()

        self.act = action.copy()
        if advance_timer:
            self.timer += 1

        return np.clip(action * action_scale + dof_init_pose, dof_lower, dof_upper)

    def policy_target_q29(self, phase, advance_timer):
        q_des_23 = self.policy_target_q23(phase, advance_timer)
        q_des_29 = self.hold_motor_q.copy()
        q_des_29[POLICY_TO_MOTOR] = q_des_23
        q_des_29[WRIST_MOTORS] = self.start_motor_q[WRIST_MOTORS]
        self.hold_motor_q = q_des_29.copy()
        return q_des_29

    def print_debug(self, stage, q_des_29):
        now = time.time()
        if now - self.last_debug_time < 0.5:
            return
        self.last_debug_time = now
        q, dq, quat_xyzw, omega = self.read_policy_state()
        projected_gravity = R.from_quat(quat_xyzw).apply(
            np.array([0.0, 0.0, -1.0], dtype=np.float32), inverse=True
        )
        q_des_23 = q_des_29[POLICY_TO_MOTOR]
        print(
            "real",
            f"stage={stage}",
            f"bypass={BYPASS_POLICY}",
            f"stand_locked={self.standing_locked}",
            f"rollout={self.policy_enabled}",
            f"timer={self.timer}",
            f"|act|max={np.max(np.abs(self.act)):.3f}",
            f"|q_des-q|={np.linalg.norm(q_des_23 - q):.3f}",
            f"|dq|={np.linalg.norm(dq):.3f}",
            f"g={projected_gravity.round(3)}",
            f"omega={omega.round(3)}",
        )

    def LowCmdWrite(self):
        if self.low_state is None:
            return
        if not self.low_level_control_enabled:
            return

        self.time_ += self.control_dt_

        if self.time_ < self.prepare_duration_:
            stage = "init_interp"
            ratio = np.clip(self.time_ / self.prepare_duration_, 0.0, 1.0)
            q_des_29 = (1.0 - ratio) * self.start_motor_q + ratio * self.init_motor_q
            self.fill_position_cmd(q_des_29)
        elif not self.policy_enabled:
            stage = "hold_init"
            q_des_29 = self.init_motor_q.copy()
            q_des_29[WRIST_MOTORS] = self.start_motor_q[WRIST_MOTORS]
            self.fill_position_cmd(q_des_29)
        else:
            stage = "rollout_policy"
            phase = min(self.timer * self.control_dt_ / self.motion_len, 1.0)
            advance_timer = phase < 1.0
            q_des_29 = self.policy_target_q29(phase=phase, advance_timer=advance_timer)
            self.fill_position_cmd(q_des_29)
        self.print_debug(stage, q_des_29)

        self.low_cmd.crc = self.crc.Crc(self.low_cmd)
        self.lowcmd_publisher_.Write(self.low_cmd)

    def ResetPolicyState(self):
        self.timer = 0
        self.act[:] = 0.0
        self.old_act[:] = 0.0
        for value in self.hist.values():
            value[:] = 0.0
        self.push_initial_history()

    def SelectStandMode(self):
        last_ret = None
        for mode in STAND_MSC_MODES:
            ret = self.msc.SelectMode(mode)
            print(f"SelectMode({mode}) ret: {ret}")
            last_ret = ret
            if ret[0] == 0:
                return mode
        raise RuntimeError(f"Failed to select stand/walk mode. Tried {STAND_MSC_MODES}, last ret: {last_ret}")

    def LockStandingMode(self):
        self.ResetPolicyState()
        self.low_level_control_enabled = False
        time.sleep(0.2)
        try:
            selected_mode = self.SelectStandMode()
            time.sleep(0.5)
            print(f"Loco Start ret: {self.loco_client.Start()}")
            time.sleep(0.2)
            print(f"Loco StopMove ret: {self.loco_client.StopMove()}")
            print(f"Standing locked through motion mode: {selected_mode}")
        except Exception:
            self.low_level_control_enabled = True
            raise
        self.standing_locked = True

    def EnablePolicy(self):
        ret = self.msc.ReleaseMode()
        print(f"ReleaseMode ret: {ret}")
        time.sleep(0.5)
        self.start_motor_q[:] = self.read_all_motor_q()
        self.hold_motor_q[:] = self.start_motor_q
        self.init_motor_q[WRIST_MOTORS] = self.start_motor_q[WRIST_MOTORS]
        self.ResetPolicyState()
        self.low_level_control_enabled = True
        self.policy_enabled = True


if __name__ == "__main__":
    print("WARNING: low-level real robot control can be dangerous.")
    print("Make sure the robot is supported, area is clear, and emergency stop is ready.")
    if BYPASS_POLICY:
        print("BYPASS_POLICY is ON: policy outputs are ignored and dof_init_pose is commanded.")
    print("The robot will first move to the standing posture for 5s.")

    interfaces = [arg for arg in sys.argv[1:] if not arg.startswith("--")]
    if interfaces:
        ChannelFactoryInitialize(0, interfaces[0])
    else:
        ChannelFactoryInitialize(0)

    runner = RealPolicyRunner()
    runner.Init()
    runner.Start()
    print("Stage 1: moving to init posture for 5s.")
    runner.WaitUntilPrepared()
    print("Stage 1 done: holding standing posture.")
    input("Press Enter once to lock standing mode...")
    runner.LockStandingMode()
    print("Standing mode locked.")
    input("Press Enter again to start imitation policy rollout...")
    runner.EnablePolicy()
    print("Policy rollout enabled. It will keep running phase=1 policy after the motion ends.")

    while True:
        time.sleep(1)

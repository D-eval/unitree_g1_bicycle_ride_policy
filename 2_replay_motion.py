import mujoco
import mujoco.viewer

import numpy as np

import time

import pickle

xml_path = "/home/wby/PBHC/description/robots/g1/g1_23dof_lock_wrist_rev_2_with_box.xml"

model = mujoco.MjModel.from_xml_path(xml_path)
data = mujoco.MjData(model)

motion_path = "/home/wby/video2robot/data/video_008/robot_motion_for_sdk.npz"

motion_data = np.load(motion_path, allow_pickle=True)

# with open(motion_path, "rb") as f:
#     motion_data = pickle.load(f)

fps = motion_data['fps']


with mujoco.viewer.launch_passive(model, data) as viewer:
    start = time.time()
    while viewer.is_running() and time.time() - start < 3000:
        step_start = time.time()

        # 控制量加入 data.ctrl
        # 定义在 xml 的 actuator 中
        # 位置控制
        temp_idx = int((step_start - start) * fps)

        if temp_idx >= motion_data['dof_pos'].shape[0]:
            temp_idx = motion_data['dof_pos'].shape[0] - 1
            print("end")


        # pd 控制
        q = data.qpos[7:7+23]
        dq = data.qvel[6:6+23]

        q29 = motion_data["dof_pos"][temp_idx]
        q_des = np.concatenate([q29[:19], q29[22:26]])
        # q_des = motion_data['dof_pos'][temp_idx, :23]
        
        kp = 200
        kd = 10
        tau = kp * (q_des - q) - kd * dq
        data.ctrl[:23] = tau


        # 直接修改角度
        # data.qpos[7:7+23] = motion_data['dof_pos'][temp_idx, :23]

        mujoco.mj_step(model, data)

        with viewer.lock():
            viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = int(data.time % 2) # toggle contact points on/off every second
            
            viewer.opt.frame = mujoco.mjtFrame.mjFRAME_BODY
            viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = 1

        viewer.sync()

        time_until_next_step = 1/fps - (time.time() - step_start)
        if time_until_next_step > 0:
            time.sleep(time_until_next_step)
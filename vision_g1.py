"""
一个gui
0重力
左边调整关节角度
编号 + 名字 + 角度
右边机器人的mujoco图像
"""
import time

import mujoco
import mujoco.viewer

import numpy as np

g1_xml_path = "/home/wby/PBHC/description/robots/g1/g1_23dof_lock_wrist_rev_2_with_box.xml"

model = mujoco.MjModel.from_xml_path(g1_xml_path)
data = mujoco.MjData(model)

model.opt.gravity[:] = 0

with mujoco.viewer.launch_passive(model, data) as viewer:
    start = time.time()
    while viewer.is_running() and time.time() -start < 3000:
        step_start = time.time()

        # 控制量加入 data.ctrl
        # 定义在 xml 的 actuator 中
        # 位置控制
        # data.ctrl[0] = np.pi/2 * np.sin(time.time() - start) #1.57

        mujoco.mj_step(model, data)

        with viewer.lock():
            viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = int(data.time % 2) # toggle contact points on/off every second
            
            viewer.opt.frame = mujoco.mjtFrame.mjFRAME_BODY
            viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = 1

        viewer.sync()

        time_until_next_step = model.opt.timestep - (time.time() - step_start)
        if time_until_next_step > 0:
            time.sleep(time_until_next_step)

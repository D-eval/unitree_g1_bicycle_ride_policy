"""
gym -> sim -> env -> actor -> viewer

_root = gym.acquire_actor_root_state_tensor(sim)

返回:

(num_actor,13)

13维:

xyz
quat
lin vel
ang vel


Acquire
申请GPU缓存
只需要一次。

以后
refresh
只是更新内容。



self.root_tensor = gymtorch.wrap_tensor(_root)
以后永远不用重新 acquire。
每一步：
gym.refresh_actor_root_state_tensor(sim)



Simulation Loop

这是 Isaac Gym 最重要的一段。

policy(action)
↓
set action
↓
simulate()
↓
fetch_result()
↓
refresh tensor()
↓
compute obs
↓
reward
↓
done




action
↓
target position
↓
PD
↓
motor torque

例如：

target = default_pose + scale * action

然后：

gym.set_dof_position_target_tensor(...)



root state
↓
teleport
↓
set_actor_root_state_tensor

DOF：

dof_state
↓
set_dof_state_tensor



sim = gym.create_sim(args.compute_device_id, args.graphics_device_id, args.physics_engine, sim_params)

asset_root = "../../assets"
asset_file = "urdf/ball.urdf"

# 创建一个asset
asset = gym.load_asset(sim, asset_root, asset_file, gymapi.AssetOptions())


# 创建一个执行器
ahandle = gym.create_actor(env, asset, pose, None, collision_group, collision_filter)
gym.set_rigid_body_color(env, ahandle, 0, gymapi.MESH_VISUAL_AND_COLLISION, color)

# 设置朝向
gym.viewer_camera_look_at(viewer, None, gymapi.Vec3(20, 5, 20), gymapi.Vec3(0, 1, 0))


# 发布话题
gym.subscribe_viewer_keyboard_event(viewer, gymapi.KEY_R, "reset")

# 初始状态
initial_state = np.copy(gym.get_sim_rigid_body_states(sim, gymapi.STATE_ALL))

# 在主循环中重置
if evt.action == "reset" and evt.value > 0:
    gym.set_sim_rigid_body_states(sim, initial_state, gymapi.STATE_ALL)

    

# 没有关闭的主循环
while not gym.query_viewer_has_closed(viewer)


# physics step
gym.simulate(sim)
gym.fetch_results(sim, True) # Q:这是干啥的？

# update the viewer
gym.step_graphics(sim)
gym.draw_viewer(viewer, sim, True)



gym.sync_frame_time(sim)



filter 的规则是：

如果两个 filter 按位与 & 非 0，那么这两个物体不碰撞。

"""

from isaacgym import gymtorch
from isaacgym import gymapi
import numpy as np
import math

import torch



env_lower = gymapi.Vec3(-3, -3, 0)
env_upper = gymapi.Vec3(3, 3, 3)
num_envs = 32
num_envs_per_raw = int(math.sqrt(num_envs))

gym = gymapi.acquire_gym()

# for x in dir(gym):
#     print(x)



sim_params = gymapi.SimParams()
sim_params.dt = 1.0 / 60.0
sim_params.gravity = gymapi.Vec3(0, 0, -9.81)
sim_params.use_gpu_pipeline = False
device = "cpu"
sim_params.up_axis = gymapi.UP_AXIS_Z

sim = gym.create_sim(0, 0, gymapi.SIM_PHYSX, sim_params)
if sim is None:
    raise RuntimeError("Failed to create Isaac Gym sim")


plane_params = gymapi.PlaneParams()
plane_params.normal = gymapi.Vec3(0, 0, 1)
gym.add_ground(sim, plane_params)



asset_root = "../assets"
asset_file = "g1_29dof_rev_1_0.urdf"


asset_options = gymapi.AssetOptions()
asset_options.default_dof_drive_mode = gymapi.DOF_MODE_POS
asset_options.collapse_fixed_joints = True
asset_options.replace_cylinder_with_capsule = True
asset_options.armature = 0.01

asset = gym.load_asset(sim, asset_root, asset_file, asset_options)
num_dofs = gym.get_asset_dof_count(asset)
dof_names = gym.get_asset_dof_names(asset)

link_names = gym.get_asset_rigid_body_names(asset)
# assert 0, link_names
num_bodies = gym.get_asset_rigid_body_count(asset)


bike_asset_options = gymapi.AssetOptions()
bike_asset_options.fix_base_link = True
bike_asset_options.default_dof_drive_mode = gymapi.DOF_MODE_NONE
bike_asset_options.replace_cylinder_with_capsule = True
bike_asset = gym.load_asset(sim, "../assets", "bike.urdf", bike_asset_options)
bike_num_dofs = gym.get_asset_dof_count(bike_asset)
bike_dof_names = gym.get_asset_dof_names(bike_asset)
print(bike_dof_names)

left_ankle_pitch_link_idx = link_names.index("left_ankle_pitch_link")
left_ankle_roll_link_idx = link_names.index("left_ankle_roll_link")
right_ankle_pitch_link_idx = link_names.index("right_ankle_pitch_link")
right_ankle_roll_link_idx = link_names.index("right_ankle_roll_link")


# 设置刚度
dof_props = gym.get_asset_dof_properties(asset)
for i, name in enumerate(dof_names):
    dof_props["driveMode"][i] = gymapi.DOF_MODE_POS
    dof_props["stiffness"][i] = 80.0
    dof_props["damping"][i] = 4.0
    if "ankle" in name:
        dof_props["stiffness"][i] = 40.0
        dof_props["damping"][i] = 2.0
    elif "shoulder" in name or "elbow" in name or "wrist" in name:
        dof_props["stiffness"][i] = 20.0
        dof_props["damping"][i] = 1.0



target_tensor = torch.zeros(
    (num_envs, num_dofs),
    dtype=torch.float32,
    device=device,
)



action_scale = torch.zeros(
    (num_envs, num_dofs + bike_num_dofs),
    dtype=torch.float32,
    device=device,
)

joint_signs = {
    "left_shoulder_pitch_joint": 1.0,
    "right_shoulder_pitch_joint": -1.0,
    "left_elbow_joint": -0.7,
    "right_elbow_joint": 0.7,
    "left_hip_pitch_joint": -0.4,
    "right_hip_pitch_joint": 0.4,
    "left_knee_joint": 0.3,
    "right_knee_joint": -0.3,
    "left_ankle_pitch_joint": 0.5,
    "left_ankle_roll_joint": 0.3,
    "right_ankle_pitch_joint": -0.5,
    "right_ankle_roll_joint": -0.3,

    "frame_to_backwheel": 0.5,
    "frame_to_handlebar": 0.5,
    "handlebar_to_frontwheel": 0.5,
}

for joint_name, sign in joint_signs.items():
    if joint_name in dof_names:
        joint_id = dof_names.index(joint_name)
        action_scale[:, joint_id] = sign
    elif joint_name in bike_dof_names:
        joint_id = bike_dof_names.index(joint_name) + len(dof_names)
        action_scale[:, joint_id] = sign

default_target_tensor = torch.zeros(
    (num_envs, num_dofs + bike_num_dofs),
    dtype=torch.float32,
    device=device,
)

box_height = 0.6
box = gym.create_box(sim, 2, 2, box_height, gymapi.AssetOptions())


np.random.seed(17)

envs = []
actors = []

for i in range(num_envs):
    env = gym.create_env(sim, env_lower, env_upper, num_envs_per_raw)
    envs.append(env)

    pose = gymapi.Transform()
    pose.p = gymapi.Vec3(0, 0, 0.8)
    pose.r = gymapi.Quat(0, 0, 0, 1)

    actor = gym.create_actor(env, asset, pose, None, i, 0)
    actors.append(actor)
    gym.set_actor_dof_properties(env, actor, dof_props)
    gym.set_actor_dof_states(env, actor, default_target_tensor, gymapi.STATE_ALL)
    gym.set_actor_dof_position_targets(env, actor, default_target_tensor)
    # gym.set_rigid_body_color(env, actor, 0, gymapi.MESH_VISUAL_AND_COLLISION)

    pose = gymapi.Transform()
    pose.p = gymapi.Vec3(0, 1, box_height/2)
    pose.r = gymapi.Quat(0, 0, 0, 1)
    
    # box_actor = gym.create_actor(env, box, pose, "box", i, 0)
    
    pose = gymapi.Transform()
    pose.p = gymapi.Vec3(0, 1, box_height * 2)
    pose.r = gymapi.Quat(0, 0, 0, 1)

    bike = gym.create_actor(env, bike_asset, pose, "bike", i, 0)


sim_num_dofs = gym.get_sim_dof_count(sim)
dofs_per_env = sim_num_dofs // num_envs
if sim_num_dofs != num_envs * dofs_per_env:
    raise RuntimeError(f"Unexpected sim dof layout: {sim_num_dofs} dofs for {num_envs} envs")
if dofs_per_env != num_dofs + bike_num_dofs:
    raise RuntimeError(
        f"Expected {num_dofs + bike_num_dofs} dofs per env, got {dofs_per_env}"
    )

sim_target_tensor = torch.zeros(
    (num_envs, dofs_per_env),
    dtype=torch.float32,
    device=device,
)
sim_default_target_tensor = torch.zeros_like(sim_target_tensor)


_contact_force = gym.acquire_net_contact_force_tensor(sim)
contact_force = gymtorch.wrap_tensor(_contact_force)



_root = gym.acquire_actor_root_state_tensor(sim)
root_states = gymtorch.wrap_tensor(_root)

_dof = gym.acquire_dof_state_tensor(sim)
dof_states = gymtorch.wrap_tensor(_dof)

_state = gym.acquire_rigid_body_state_tensor(sim)
rb_state = gymtorch.wrap_tensor(_state)


viewer = gym.create_viewer(sim, gymapi.CameraProperties())
if viewer is None:
    print("*** Failed to create viewer")
    quit()
gym.subscribe_viewer_keyboard_event(viewer, gymapi.KEY_R, "reset")
initial_state = np.copy(gym.get_sim_rigid_body_states(sim, gymapi.STATE_ALL))


while not gym.query_viewer_has_closed(viewer):
    for evt in gym.query_viewer_action_events(viewer):
        if evt.action=="reset" and evt.value>0:
            gym.set_sim_rigid_body_states(sim, initial_state, gymapi.STATE_ALL)
            for env, actor in zip(envs, actors):
                gym.set_actor_dof_states(env, actor, default_target_tensor, gymapi.STATE_ALL)
                sim_default_target_tensor[:, :num_dofs] = default_target_tensor
                gym.set_dof_position_target_tensor(
                    sim,
                    gymtorch.unwrap_tensor(sim_default_target_tensor),
                )

    # control policy

    t = gym.get_sim_time(sim)

    target_tensor = default_target_tensor + action_scale * math.sin(t)
    
    gym.set_dof_position_target_tensor(
        sim,
        gymtorch.unwrap_tensor(target_tensor),
    )

    gym.simulate(sim)
    gym.fetch_results(sim,True) # Q:fetch_results 是把results fetch到哪里？

    gym.refresh_net_contact_force_tensor(sim)
    gym.refresh_actor_root_state_tensor(sim)
    gym.refresh_dof_state_tensor(sim)
    gym.refresh_rigid_body_state_tensor(sim) # has no attribute

    # print(contact_force)
    # print(contact_force.shape)
    # print(num_bodies)

    # # compute reward
    # contact_force_fla = torch.unflatten(contact_force, 0, (num_envs, num_bodies + 1))
    # # print(contact_force_fla.shape)

    # rb_state_fla = torch.unflatten(rb_state, 0, (num_envs, num_bodies + 1))
    # print(rb_state_fla.shape) # (num_envs, num_bodys, 13)

    # position = rb_state[..., 0:3]
    # quaternion = rb_state[..., 3:7]
    # linear_velocity = rb_state[..., 7:10]
    # angular_velocity = rb_state[..., 10:13]
    
    # # left_ankle_pitch_link_idx = link_names.index("left_ankle_pitch_link")
    # ankle_pos = rb_state_fla[:,[left_ankle_pitch_link_idx, right_ankle_pitch_link_idx], 0:7]


    gym.step_graphics(sim)
    gym.draw_viewer(viewer,sim,True)

    gym.sync_frame_time(sim)

gym.destroy_viewer(viewer)
gym.destroy_sim(sim)


# ankle_scan



# (B, D)

# rnn
# (B, T, D) -> (B, 1, d)

# (B, T, 23) -> 
# rnn_critic (B, 1, 1),
# rnn_action -> mu (B, 1, 23) sigma (B, 1, 23) rand -> action = mu + sigma * rand

# sim -> reward
# rnn_critic -> reward
# rnn_action

# policy

# (B, N, D)

# DL -> RL

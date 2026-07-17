import numpy as np


G1_NUM_MOTOR = 29
POLICY_NUM_DOF = 23

LEFT_HIP_PITCH = 0
LEFT_HIP_ROLL = 1
LEFT_HIP_YAW = 2
LEFT_KNEE = 3
LEFT_ANKLE_PITCH = 4
LEFT_ANKLE_ROLL = 5
RIGHT_HIP_PITCH = 6
RIGHT_HIP_ROLL = 7
RIGHT_HIP_YAW = 8
RIGHT_KNEE = 9
RIGHT_ANKLE_PITCH = 10
RIGHT_ANKLE_ROLL = 11
WAIST_YAW = 12
WAIST_ROLL = 13
WAIST_PITCH = 14
LEFT_SHOULDER_PITCH = 15
LEFT_SHOULDER_ROLL = 16
LEFT_SHOULDER_YAW = 17
LEFT_ELBOW = 18
LEFT_WRIST_ROLL = 19
LEFT_WRIST_PITCH = 20
LEFT_WRIST_YAW = 21
RIGHT_SHOULDER_PITCH = 22
RIGHT_SHOULDER_ROLL = 23
RIGHT_SHOULDER_YAW = 24
RIGHT_ELBOW = 25
RIGHT_WRIST_ROLL = 26
RIGHT_WRIST_PITCH = 27
RIGHT_WRIST_YAW = 28

POLICY_TO_MOTOR = np.array([
    LEFT_HIP_PITCH,
    LEFT_HIP_ROLL,
    LEFT_HIP_YAW,
    LEFT_KNEE,
    LEFT_ANKLE_PITCH,
    LEFT_ANKLE_ROLL,
    RIGHT_HIP_PITCH,
    RIGHT_HIP_ROLL,
    RIGHT_HIP_YAW,
    RIGHT_KNEE,
    RIGHT_ANKLE_PITCH,
    RIGHT_ANKLE_ROLL,
    WAIST_YAW,
    WAIST_ROLL,
    WAIST_PITCH,
    LEFT_SHOULDER_PITCH,
    LEFT_SHOULDER_ROLL,
    LEFT_SHOULDER_YAW,
    LEFT_ELBOW,
    RIGHT_SHOULDER_PITCH,
    RIGHT_SHOULDER_ROLL,
    RIGHT_SHOULDER_YAW,
    RIGHT_ELBOW,
], dtype=np.int64)

WRIST_MOTORS = np.array([
    LEFT_WRIST_ROLL,
    LEFT_WRIST_PITCH,
    LEFT_WRIST_YAW,
    RIGHT_WRIST_ROLL,
    RIGHT_WRIST_PITCH,
    RIGHT_WRIST_YAW,
], dtype=np.int64)

dof_init_pose = np.array([
    -0.1, 0.0, 0.0, 0.3, -0.2, 0.0,
    -0.1, 0.0, 0.0, 0.3, -0.2, 0.0,
    0.0, 0.0, 0.0,
    0.2, 0.2, 0.0, 0.9,
    0.2, -0.2, 0.0, 0.9,
], dtype=np.float32)

dof_lower = np.array([
    -2.5307, -0.5236, -2.7576, -0.087267, -0.87267, -0.2618,
    -2.5307, -2.9671, -2.7576, -0.087267, -0.87267, -0.2618,
    -2.618, -0.52, -0.52,
    -3.0892, -1.5882, -2.618, -1.0472,
    -3.0892, -2.2515, -2.618, -1.0472,
], dtype=np.float32)

dof_upper = np.array([
    2.8798, 2.9671, 2.7576, 2.8798, 0.5236, 0.2618,
    2.8798, 0.5236, 2.7576, 2.8798, 0.5236, 0.2618,
    2.618, 0.52, 0.52,
    2.6704, 2.2515, 2.618, 2.0944,
    2.6704, 1.5882, 2.618, 2.0944,
], dtype=np.float32)

policy_kp = np.array([
    100, 100, 100, 150, 40, 40,
    100, 100, 100, 150, 40, 40,
    400, 400, 400,
    100, 100, 50, 50,
    100, 100, 50, 50,
], dtype=np.float32)

policy_kd = np.array([
    2.0, 2.0, 2.0, 4.0, 2.0, 2.0,
    2.0, 2.0, 2.0, 4.0, 2.0, 2.0,
    5.0, 5.0, 5.0,
    2.0, 2.0, 2.0, 2.0,
    2.0, 2.0, 2.0, 2.0,
], dtype=np.float32)

torque_limit = np.array([
    88, 139, 88, 139, 50, 50,
    88, 139, 88, 139, 50, 50,
    88, 50, 50,
    25, 25, 25, 25,
    25, 25, 25, 25,
], dtype=np.float32)

motor_kp = np.full(G1_NUM_MOTOR, 40.0, dtype=np.float32)
motor_kd = np.full(G1_NUM_MOTOR, 1.0, dtype=np.float32)
motor_kp[POLICY_TO_MOTOR] = policy_kp
motor_kd[POLICY_TO_MOTOR] = policy_kd

action_scale = 0.25
sim_dt = 1 / 500
decimation = 10
policy_dt = sim_dt * decimation

# 从 0 学习 unitree g1 模仿学习

目标，你的自定义机器人和对u1资源的利用应当并行进行：
1、掌握自定义骨骼模型并在 mojoco 仿真， 同时能对 u1 进行仿真。
2、录制并保存你的机器人的动作序列，掌握加载动作序列需要的最小格式
3、掌握 rsl_rl, isaac_gym 的train,play,sim2sim,sim2real流程，能迁移到各种结构、目标
4、训练你的模型模仿你录制的动作序列，以及 u1 模仿他的动作序列
5、掌握 unitree_sdk2_python 的用法
6、通用轨迹跟踪策略：ProtoMotions

默认读者已经掌握了 PPO 原理

最小的 g1 代码

包含

1、加载 g1 骨骼，在 mujoco 仿真
加载

 

stable any pose

stable cycle pose


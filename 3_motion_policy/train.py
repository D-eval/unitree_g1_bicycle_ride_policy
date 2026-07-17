from rsl_rl.runners import OnPolicyRunner

from g1_env import G1Env

env = G1Env()

train_cfg = {
    "runner": {
        "num_steps_per_env": 24,
        "max_iterations": 10000,
        "save_interval": 100,
    },
    "algorithm": {
        "learning_rate": 1e-3,
        "num_learning_epochs": 5,
        "num_mini_batches": 4,
        "gamma": 0.99,
        "lam": 0.95,
    },
    "policy": {
        "actor_hidden_dims": [512, 256, 128],
        "critic_hidden_dims": [512, 256, 128],
        "activation": "elu",
    },
}

runner = OnPolicyRunner(env, train_cfg, log_dir="./logs/g1_stand", device="cuda:0")
runner.learn(num_learning_iterations=10000)


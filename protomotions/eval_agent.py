# import os
# import sys
# from pathlib import Path

# import hydra
# from hydra.utils import instantiate
# from omegaconf import OmegaConf

# has_robot_arg = False
# simulator = None
# for arg in sys.argv:
#     # This hack ensures that isaacgym is imported before any torch modules.
#     # The reason it is here (and not in the main func) is due to pytorch lightning multi-gpu behavior.
#     if "robot" in arg:
#         has_robot_arg = True
#     if "simulator" in arg:
#         if not has_robot_arg:
#             raise ValueError("+robot argument should be provided before +simulator")
#         if "isaacgym" in arg.split("=")[-1]:
#             import isaacgym  # noqa: F401

#             simulator = "isaacgym"
#         elif "isaaclab" in arg.split("=")[-1]:
#             from isaaclab.app import AppLauncher

#             simulator = "isaaclab"

#         elif "genesis" in arg.split("=")[-1]:
#             simulator = "genesis"

# from lightning.fabric import Fabric  # noqa: E402
# from utils.config_utils import *  # noqa: E402, F403

# from protomotions.agents.ppo.agent import PPO  # noqa: E402


# @hydra.main(config_path="config")
# def main(override_config: OmegaConf):
#     os.chdir(hydra.utils.get_original_cwd())

#     if override_config.checkpoint is not None:
#         has_config = True

#         checkpoint = Path(override_config.checkpoint)
#         config_path = checkpoint.parent / "config.yaml"
#         if not config_path.exists():
#             config_path = checkpoint.parent.parent / "config.yaml"
#             if not config_path.exists():
#                 has_config = False
#                 print(f"Could not find config path: {config_path}")

#         if has_config:
#             print(f"Loading training config file from {config_path}")
#             with open(config_path) as file:
#                 train_config = OmegaConf.load(file)

#             if train_config.eval_overrides is not None:
#                 train_config = OmegaConf.merge(
#                     train_config, train_config.eval_overrides
#                 )

#             config = OmegaConf.merge(train_config, override_config)
#         else:
#             config = override_config
#     else:
#         if override_config.eval_overrides is not None:
#             config = override_config.copy()
#             eval_overrides = OmegaConf.to_container(config.eval_overrides, resolve=True)
#             for arg in sys.argv[1:]:
#                 if not arg.startswith("+"):
#                     key = arg.split("=")[0]
#                     if key in eval_overrides:
#                         del eval_overrides[key]
#             config.eval_overrides = OmegaConf.create(eval_overrides)
#             config = OmegaConf.merge(config, eval_overrides)
#         else:
#             config = override_config

#     fabric: Fabric = instantiate(config.fabric)
#     fabric.launch()

#     if simulator == "isaaclab":
#         app_launcher = AppLauncher({"headless": config.headless})
#         simulation_app = app_launcher.app
#         env = instantiate(
#             config.env, device=fabric.device, simulation_app=simulation_app
#         )
#     else:
#         env = instantiate(config.env, device=fabric.device)

#     agent: PPO = instantiate(config.agent, env=env, fabric=fabric)
#     agent.setup()
#     agent.load(config.checkpoint)

#     agent.evaluate_policy()


# if __name__ == "__main__":
#     main()


import os
import sys
from pathlib import Path
import hydra
from hydra.utils import instantiate
from omegaconf import OmegaConf

# 解析命令行参数
has_robot_arg = False
simulator = None
for arg in sys.argv:
    if "robot" in arg:
        has_robot_arg = True
    if "simulator" in arg:
        if not has_robot_arg:
            raise ValueError("+robot argument should be provided before +simulator")
        if "isaacgym" in arg.split("=")[-1]:
            import isaacgym  # noqa: F401
            simulator = "isaacgym"
        elif "isaaclab" in arg.split("=")[-1]:
            from isaaclab.app import AppLauncher
            simulator = "isaaclab"
        elif "genesis" in arg.split("=")[-1]:
            simulator = "genesis"

from lightning.fabric import Fabric  # noqa: E402
from utils.config_utils import *  # noqa: E402, F403
from protomotions.agents.ppo.agent import PPO  # noqa: E402

@hydra.main(config_path="config")  # 确保 config 路径正确
def main(override_config: OmegaConf):
    os.chdir(hydra.utils.get_original_cwd())

    # 打印调试信息，查看加载的配置
    print(OmegaConf.to_yaml(override_config))

    # 获取 fabric 配置，提供默认值
    fabric_config = override_config.get('fabric', {})  # 获取 fabric 配置，若无则使用空字典

    # 实例化 fabric
    fabric: Fabric = instantiate(fabric_config)

    # 检查是否有 'launch' 键，且其为布尔值
    if 'launch' in fabric_config and isinstance(fabric_config['launch'], bool):
        launch_flag = fabric_config['launch']  # 获取布尔值，控制是否启动
    else:
        launch_flag = True  # 默认值为 True

    # 启动 fabric
    if launch_flag:
        fabric.launch()  # 仅在 launch_flag 为 True 时调用 launch 方法

    # 根据模拟器类型选择环境
    if simulator == "isaaclab":
        app_launcher = AppLauncher({"headless": override_config.headless})
        simulation_app = app_launcher.app
        env = instantiate(override_config.env, device=fabric.device, simulation_app=simulation_app)
    else:
        env = instantiate(override_config.env, device=fabric.device)

    # 实例化 agent 并加载 checkpoint
    agent: PPO = instantiate(override_config.agent, env=env, fabric=fabric)
    agent.setup()
    agent.load(override_config.checkpoint)

    # 评估策略
    agent.evaluate_policy()

if __name__ == "__main__":
    main()

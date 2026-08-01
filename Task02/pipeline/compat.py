try:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset          # >= 0.4
except ImportError:
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset   # older

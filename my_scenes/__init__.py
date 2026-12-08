# Register benchmark-only robot before task constructors become available.
from robots.fetch import DSFetch  # noqa: F401

from .my_robocasa import MyRoboCasaScene
from .my_robocasa_takeitback import MyRoboCasaSceneTakeItBack
from .my_robocasa_takeitback_tray import MyRoboCasaSceneTakeItBackTray
from .my_robocasa_takeit import MyRoboCasaSceneTakeIt
from .my_robocasa_fridge_picture import MyRoboCasaFridgePicture
from .my_robocasa_fridge_veggies import MyRoboCasaFridgeVeggies
from utils.scene_utils import get_actor_size, degree_to_quanterion

# MIKASA benchmark tasks. Imports run their @register_env decorators.
from .cabinet_retrieval import CabinetRetrievalTask  # noqa: F401
from .cabinet_search import CabinetSearchTask  # noqa: F401
from .same_drawer import SameDrawerTask  # noqa: F401
from .season_dish import SeasonDishTask  # noqa: F401
from .water_plants import WaterPlantsTask  # noqa: F401
from .depth_recall_v1 import DepthRecallV1Task  # noqa: F401
# 2026-12 zone tasks (my_scenes/kitchen_zones.py)
from .interrupted_cooking import InterruptedCookingTask  # noqa: F401
from .mirror_assembly import MirrorAssemblyTask  # noqa: F401
from .inventory_restock import InventoryRestockTask  # noqa: F401

__all__ = [
    "MyRoboCasaScene",
    "MyRoboCasaSceneTakeItBack",
    "MyRoboCasaSceneTakeItBackTray",
    "MyRoboCasaSceneTakeIt",
    "MyRoboCasaFridgePicture",
    "MyRoboCasaFridgeVeggies",
    "CabinetRetrievalTask",
    "CabinetSearchTask",
    "SeasonDishTask",
    "SameDrawerTask",
    "WaterPlantsTask",
    "DepthRecallV1Task",
    "InterruptedCookingTask",
    "MirrorAssemblyTask",
    "InventoryRestockTask",
    "get_actor_size",
    "degree_to_quanterion",
]

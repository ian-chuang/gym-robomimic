from gymnasium.envs.registration import register
from pathlib import Path
import json
import mimicgen

META_FOLDER = Path(__file__).resolve().parent / "meta"

env_to_meta = {
    "coffee-d0-v0": "coffee_d0.json",
    "kitchen-d0-v0": "kitchen_d0.json",
    "mug-cleanup-d0-v0": "mug_cleanup_d0.json",
    "threading-d0-v0": "threading_d0.json",
    "coffee-preparation-d0-v0": "coffee_preparation_d0.json",
}

for env_id, meta_file in env_to_meta.items():
    # open json file to get env args
    with open(META_FOLDER / meta_file, "r") as f:
        env_meta = json.load(f)
    register(
        id=f"gym_robomimic/{env_id}",
        entry_point=f"gym_robomimic.env:RoboMimicEnv",
        # Even after seeding, the rendered observations are slightly different,
        # so we set `nondeterministic=True` to pass `check_env` tests
        nondeterministic=True,
        kwargs={
            "env_meta": env_meta,
        }
    )

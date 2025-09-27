from gymnasium.envs.registration import register
from pathlib import Path
import json
import mimicgen

META_FOLDER = Path(__file__).resolve().parent / "meta"

env_to_meta = {
    "hammer-cleanup-d0-v0": "hammer_cleanup_d0.json",
    "three-piece-assembly-d1-v0": "three_piece_assembly_d1.json",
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

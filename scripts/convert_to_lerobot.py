import gym_robomimic
import gymnasium as gym
from lerobot.datasets.lerobot_dataset import LeRobotDataset
import numpy as np
import h5py
import os

def main(args):
    env = args.env
    hdf5_path = args.hdf5_path
    repo_id = args.repo_id
    task = args.task
    fps = args.fps

    # check if dataset directory exists and ask to delete or resume
    resume = False
    dataset_path = f'outputs/lerobot/{repo_id}'
    if os.path.exists(dataset_path):
        c = input("dataset directory already exists. You can either resume (r) or delete it (d) or cancel (any other key): ")
        if c == "d":
            os.system(f"rm -rf {dataset_path}")
        elif c == "r":
            resume = True
        else:
            print("If you want to resume, run the script with the --resume flag instead.")
            return

    # open mimicgen hdf5 file
    f = h5py.File(hdf5_path, "r")
    demos = list(f["data"].keys())
    num_episodes = len(demos)

    # make mimicgen env
    env = gym.make(env)
    obs, info = env.reset()
    image_features = {}
    for key, dim in zip(env.unwrapped.image_keys, env.unwrapped.image_dims):
        image_features[f"observation.images.{key}"] = {'dtype': 'video', 'shape': dim, 'names': ['height', 'width', 'channel']}
    
    if not resume:
        dataset = LeRobotDataset.create(
            repo_id,
            fps,
            root=dataset_path,
            features = {
                "action": {"dtype": "float32", "shape": (env.unwrapped.action_dim,), 'names': None},
                "observation.state": {"dtype": "float32", "shape": (env.unwrapped.state_dim,), 'names': None},
                "observation.environment_state": {"dtype": "float32", "shape": (env.unwrapped.environment_state_dim,), 'names': None},
                **image_features,
            },
            image_writer_threads=4 * 2
        )
    else:
        dataset = LeRobotDataset(
            repo_id,
            root=dataset_path,
        )
        dataset.start_image_writer(num_threads=4 * 2)

    while dataset.num_episodes < 2:
        i = dataset.num_episodes
        print(f"Processing episode {i}")
        demo_key = demos[i]
        init_state = f["data/{}/states".format(demo_key)][0]
        model_xml = f["data/{}".format(demo_key)].attrs["model_file"]
        initial_state_dict = dict(states=init_state, model=model_xml)
        env.reset_to(initial_state_dict)
        actions = f["data/{}/actions".format(demo_key)][:]            
        success = False
        for action in actions:
            obs, reward, is_success, _, info = env.step(action)
            frame = {
                "action": action.astype(np.float32),
                "observation.state": obs['agent_pos'].astype(np.float32),
                "observation.environment_state": obs['environment_state'].astype(np.float32),
                **{f"observation.images.{k}": v for k,v in obs['pixels'].items()},
            }
            dataset.add_frame(frame, task=task)
            success = success or is_success

        if not success:
            print(f"Episode {i} did not succeed")
            dataset.clear_episode_buffer()
            continue

        dataset.save_episode()
        print(f"Episode {i} saved")

    dataset.push_to_hub()


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--env', type=str, default="gym_robomimic/three-piece-assembly-d1-v0")
    parser.add_argument('--hdf5_path', type=str, default="outputs/datasets/mimicgen/core/three_piece_assembly_d1.hdf5")
    parser.add_argument('--repo_id', type=str, default="iantc104/mimicgen_sim_three_piece_assembly_d1")
    parser.add_argument('--task', type=str, default="assemble the three pieces")
    parser.add_argument('--fps', type=int, default=20)
    args = parser.parse_args()
    main(args)





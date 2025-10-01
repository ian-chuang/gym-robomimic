import gym_robomimic
import gymnasium as gym
from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
import numpy as np
import h5py
import os

def main(args):
    env = args.env
    hdf5_path = args.hdf5_path
    repo_id = args.repo_id
    ref_repo_id = args.ref_repo_id
    reset_prob = args.reset_prob
    task = args.task
    fps = args.fps
    num_episodes = args.num_episodes
    min_episode_length = args.min_episode_length
    max_noise_scale = args.max_noise_scale
    assert 0.0 <= reset_prob and reset_prob <= 1.0

    # check if dataset directory exists and ask to delete or resume
    resume = False
    dataset_path = f'outputs/lerobot/{repo_id}'
    if os.path.exists(dataset_path):
        c = input("dataset directory already exists. You can either resume (r) or delete it (d) or cancel (any other key). WARNING: resuming might have issues? ")
        if c == "d":
            os.system(f"rm -rf {dataset_path}")
        elif c == "r":
            resume = True
        else:
            print("If you want to resume, run the script with the --resume flag instead.")
            return
        
    # open ref dataset and extract action std
    ref_meta = LeRobotDatasetMetadata(repo_id=ref_repo_id)
    action_std = ref_meta.stats['action']['std']

    # open mimicgen hdf5 file
    f = h5py.File(hdf5_path, "r")
    demos = list(f["data"].keys())
    dataset_num_ep = len(demos)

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

    while dataset.num_episodes < num_episodes:
        # get episode data and reset env
        i = dataset.num_episodes
        print(f"Processing episode {i}")
        ds_idx = i % dataset_num_ep  # loop around if num_episodes > dataset_num_ep
        demo_key = demos[ds_idx]
        actions = list(f["data/{}/actions".format(demo_key)][:])
        if np.random.rand() < reset_prob:
            obs, info = env.reset()
            print("Environment reset to random state")
        else:
            init_state = f["data/{}/states".format(demo_key)][0]
            model_xml = f["data/{}".format(demo_key)].attrs["model_file"]
            initial_state_dict = dict(states=init_state, model=model_xml)
            env.reset_to(initial_state_dict)
            print(f"Environment reset to demo {demo_key}")

        # split actions into clean and noisy parts
        start_idx = np.random.randint(0, len(actions))
        clean_action = actions[:start_idx]
        noisy_action = actions[start_idx:]
        final_action = actions[-1]
        final_action[:6] = 0.0 # TODO specific to single arm
        noisy_action = noisy_action + [final_action] * (min_episode_length - len(noisy_action))

        # run env cleanly for a bit
        for action in clean_action:
            obs, _, _, _, info = env.step(action)
        noise_scale = np.random.uniform(0, max_noise_scale)
        # run env with noisy actions
        for action in noisy_action:
            action += np.random.normal(size=action.shape) * action_std * noise_scale
            obs, reward, is_success, _, info = env.step(action)
            frame = {
                "action": action.astype(np.float32),
                "observation.state": obs['agent_pos'].astype(np.float32),
                "observation.environment_state": obs['environment_state'].astype(np.float32),
                **{f"observation.images.{k}": v for k,v in obs['pixels'].items()},
                'task': task,
            }
            dataset.add_frame(frame)

        # save episode
        dataset.save_episode()
        print(f"Episode {i} saved")


    env.close()

    dataset.push_to_hub()


if __name__ == '__main__':
    """
    python create_noisy_dataset.py \
        --env gym_robomimic/mug-cleanup-d0-v0 \
        --hdf5_path outputs/datasets/mimicgen/core/mug_cleanup_d0.hdf5 \
        --repo_id iantc104/mimicgen_sim_mug_cleanup_d0_noisy \
        --ref_repo_id iantc104/mimicgen_sim_mug_cleanup_d0 \
        --max_noise_scale 1.0 \
        --reset_prob 0.1 \
        --min_episode_length 50 \
        --num_episodes 1000 \
        --task "mug cleanup" \
        --fps 20

    python create_noisy_dataset.py \
        --env gym_robomimic/coffee-d0-v0 \
        --hdf5_path outputs/datasets/mimicgen/core/coffee_d0.hdf5 \
        --repo_id iantc104/mimicgen_sim_coffee_d0_noisy \
        --ref_repo_id iantc104/mimicgen_sim_coffee_d0 \
        --max_noise_scale 1.0 \
        --reset_prob 0.1 \
        --min_episode_length 50 \
        --num_episodes 1000 \
        --task "coffee" \
        --fps 20

    python create_noisy_dataset.py \
        --env gym_robomimic/kitchen-d0-v0 \
        --hdf5_path outputs/datasets/mimicgen/core/kitchen_d0.hdf5 \
        --repo_id iantc104/mimicgen_sim_kitchen_d0_noisy \
        --ref_repo_id iantc104/mimicgen_sim_kitchen_d0 \
        --max_noise_scale 1.0 \
        --reset_prob 0.1 \
        --min_episode_length 50 \
        --num_episodes 1000 \
        --task "kitchen" \
        --fps 20

    python create_noisy_dataset.py \
        --env gym_robomimic/threading-d0-v0 \
        --hdf5_path outputs/datasets/mimicgen/core/threading_d0.hdf5 \
        --repo_id iantc104/mimicgen_sim_threading_d0_noisy \
        --ref_repo_id iantc104/mimicgen_sim_threading_d0 \
        --max_noise_scale 1.0 \
        --reset_prob 0.1 \
        --min_episode_length 50 \
        --num_episodes 1000 \
        --task "threading" \
        --fps 20

    python create_noisy_dataset.py \
        --env gym_robomimic/coffee-preparation-d0-v0 \
        --hdf5_path outputs/datasets/mimicgen/core/coffee_preparation_d0.hdf5 \
        --repo_id iantc104/mimicgen_sim_coffee_preparation_d0_noisy \
        --ref_repo_id iantc104/mimicgen_sim_coffee_preparation_d0 \
        --max_noise_scale 1.0 \
        --reset_prob 0.1 \
        --min_episode_length 50 \
        --num_episodes 1000 \
        --task "coffee preparation" \
        --fps 20
    """
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--env', type=str, default="gym_robomimic/three-piece-assembly-d1-v0")
    parser.add_argument('--hdf5_path', type=str, default="outputs/datasets/mimicgen/core/three_piece_assembly_d1.hdf5")
    parser.add_argument('--ref_repo_id', type=str, default="iantc104/mimicgen_sim_three_piece_assembly_d1")
    parser.add_argument('--repo_id', type=str, default="iantc104/mimicgen_sim_three_piece_assembly_d1_noisy")
    parser.add_argument('--max_noise_scale', type=float, default=1.0)
    parser.add_argument('--reset_prob', type=float, default=0.1)
    parser.add_argument('--min_episode_length', type=int, default=50)
    parser.add_argument('--num_episodes', type=int, default=5000)
    parser.add_argument('--task', type=str, default="assemble the three pieces")
    parser.add_argument('--fps', type=int, default=20)
    args = parser.parse_args()
    main(args)





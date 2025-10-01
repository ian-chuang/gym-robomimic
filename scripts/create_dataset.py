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
    max_episodes = args.max_episodes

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


    progress_file = os.path.join(dataset_path, "progress.txt")
    success_index_file = os.path.join(dataset_path, "success.txt")
    failure_index_file = os.path.join(dataset_path, "failure.txt")
    # load progress if resuming
    start_index = 0
    if resume and os.path.exists(progress_file):
        with open(progress_file, "r") as fprog:
            start_index = int(fprog.read().strip())
        print(f"Resuming from episode index {start_index}")

    for i in range(start_index, num_episodes):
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
                'task': task,
            }
            dataset.add_frame(frame)
            success = success or is_success

        if not success:
            print(f"Episode {i} did not succeed")
            dataset._wait_image_writer()
            dataset.clear_episode_buffer()

            # append to file of failed indexes
            with open(failure_index_file, "a") as file:
                file.write(f"{i}\n")
        else:
            dataset.save_episode()
            print(f"Episode {i} saved")

            # append to file of successful indexes
            with open(success_index_file, "a") as file:
                file.write(f"{i}\n")

        # update progress after processing (success or fail)
        with open(progress_file, "w") as fprog:
            fprog.write(str(i + 1))

        if dataset.num_episodes >= max_episodes:
            print(f"Reached max episodes of {max_episodes}, stopping.")
            break

    env.close()

    dataset.push_to_hub()


if __name__ == '__main__':
    """
    python create_dataset.py \
        --env gym_robomimic/mug-cleanup-d0-v0 \
        --hdf5_path outputs/datasets/mimicgen/core/mug_cleanup_d0.hdf5 \
        --repo_id iantc104/mimicgen_sim_mug_cleanup_d0 \
        --task "mug cleanup" \
        --max_episodes 100 \
        --fps 20

    python create_dataset.py \
        --env gym_robomimic/coffee-d0-v0 \
        --hdf5_path outputs/datasets/mimicgen/core/coffee_d0.hdf5 \
        --repo_id iantc104/mimicgen_sim_coffee_d0 \
        --task "coffee" \
        --max_episodes 100 \
        --fps 20

    python create_dataset.py \
        --env gym_robomimic/kitchen-d0-v0 \
        --hdf5_path outputs/datasets/mimicgen/core/kitchen_d0.hdf5 \
        --repo_id iantc104/mimicgen_sim_kitchen_d0 \
        --task "kitchen" \
        --max_episodes 100 \
        --fps 20

    python create_dataset.py \
        --env gym_robomimic/threading-d0-v0 \
        --hdf5_path outputs/datasets/mimicgen/core/threading_d0.hdf5 \
        --repo_id iantc104/mimicgen_sim_threading_d0 \
        --task "threading" \
        --max_episodes 100 \
        --fps 20

    python create_dataset.py \
        --env gym_robomimic/coffee-preparation-d0-v0 \
        --hdf5_path outputs/datasets/mimicgen/core/coffee_preparation_d0.hdf5 \
        --repo_id iantc104/mimicgen_sim_coffee_preparation_d0 \
        --task "coffee preparation" \
        --max_episodes 100 \
        --fps 20
    """
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--env', type=str, default="gym_robomimic/mug-cleanup-d0-v0")
    parser.add_argument('--hdf5_path', type=str, default="outputs/datasets/mimicgen/core/mug_cleanup_d0.hdf5")
    parser.add_argument('--repo_id', type=str, default="iantc104/mimicgen_sim_mug_cleanup_d0")
    parser.add_argument('--task', type=str, default="mug cleanup")
    parser.add_argument('--max_episodes', type=int, default=100)
    parser.add_argument('--fps', type=int, default=20)
    args = parser.parse_args()
    main(args)





# gym_robomimic
lerobot style gym env for robomimic

```bash
conda install cmake
pip install git+https://github.com/ian-chuang/gym-robomimic.git
# pip install lerobot==0.3.3 
pip install git+https://github.com/huggingface/lerobot.git@e3b572992e2d66d44e0e6e9f02fdf40d6f484866
conda install ffmpeg=7.1.1 -c conda-forge
```

```bash
cd scripts
python download_mimicgen_datasets.py --dataset_type core --tasks all --download_dir outputs/datasets/mimicgen --dry_run
python download_mimicgen_datasets.py --dataset_type core --tasks three_piece_assembly_d1 --download_dir outputs/datasets/mimicgen
```

# gym_robomimic
lerobot style gym env for robomimic

```bash
conda install cmake
pip install git+https://github.com/ian-chuang/gym-robomimic.git
pip install git+https://github.com/huggingface/lerobot
conda install ffmpeg=7.1.1 -c conda-forge
```

```bash
cd scripts
python download_mimicgen_datasets.py --dataset_type core --tasks all --download_dir outputs/datasets/mimicgen --dry_run
python download_mimicgen_datasets.py --dataset_type core --tasks coffee_preparation_d0 --download_dir outputs/datasets/mimicgen
```

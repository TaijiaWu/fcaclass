from huggingface_hub import snapshot_download
snapshot_download(
repo_id="pandalla/datatager_legal_split_cases",
repo_type="dataset",
local_dir="E:\MultiGliclass",
local_dir_use_symlinks=False,
resume_download=True # 如需权限
)

# from datasets import load_dataset

# ds = load_dataset("pandalla/datatager_legal_split_cases")
https://github.com/LiuHC0428/LAW-GPT.git
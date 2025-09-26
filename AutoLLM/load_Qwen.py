import os
from huggingface_hub import snapshot_download
# 设置环境变量，此处使用 HuggingFace 镜像网站
# 1. 设置环境变量，指向镜像网站（这一步依然有效且推荐）
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

# 2. 定义模型ID和本地保存目录
# 注意：Qwen2.5不是一个标准的模型名称，这里使用了正确的 Qwen2-1.5B 模型ID
repo_id = "Qwen/Qwen2-1.5B-Instruct"
local_dir = "Qwen2-1.5B-Instruct-local" # 您可以自定义本地文件夹名

# 3. 使用 Python 函数下载模型
print(f"正在从 {repo_id} 下载模型到 {local_dir}...")
try:
    snapshot_download(
        repo_id=repo_id,
        local_dir=local_dir,
        local_dir_use_symlinks=False, # 建议设为False，避免符号链接问题
        resume_download=True # 支持断点续传
    )
    print(f"模型下载完成！已保存到 '{local_dir}' 文件夹。")
except Exception as e:
    print(f"下载过程中发生错误: {e}")
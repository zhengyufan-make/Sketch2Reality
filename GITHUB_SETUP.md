# 从 GitHub 获取与运行

仓库包含项目源代码、示例和测试。模型权重、Python 虚拟环境、生成结果和本机测试资料未上传；README 中指向 `outputs/` 的历史结果仅在原电脑上存在，实验脚本如果依赖这些结果，需要先自行生成数据。

```powershell
git clone --recurse-submodules https://github.com/zhengyufan-make/Sketch2Reality.git
cd Sketch2Reality
# 如果克隆时未使用 --recurse-submodules：
git submodule update --init --recursive
# 创建环境，并按 models.lock.json 下载缺失模型（约 5.39 GiB）
powershell -ExecutionPolicy Bypass -File .\setup.ps1 -FetchModels
powershell -ExecutionPolicy Bypass -File .\start.ps1
```

请参阅 README 中的运行说明。需要兼容的 NVIDIA CUDA 环境、Python 3.11 和足够的磁盘空间；模型下载及使用应遵守各模型的许可要求。上游 img2img-turbo 通过 Git 子模块固定在项目使用的版本。

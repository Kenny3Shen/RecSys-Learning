# RecSys：基于 MovieLens 1M 的深度学习电影推荐

本项目基于仓库内置的 MovieLens 1M 数据集，实现一个 PyTorch 电影推荐系统。模型使用 Neural Collaborative Filtering 思路，结合用户 ID、电影 ID、电影类型和用户人口统计特征进行 Top-K 推荐。

## 环境配置

`RecSys` 是独立的 uv 项目。请进入 `RecSys` 目录后再执行环境和训练命令。

当前环境为 WSL2 + GTX 1070 Ti。由于最新版 PyTorch CUDA wheel 可能不再包含 Pascal 架构需要的内核，本项目固定使用 CUDA 11.8 版本：

- `torch==2.7.1`
- `torchvision==0.22.1`
- `polars`
- PyTorch CUDA wheel 源：`https://download.pytorch.org/whl/cu118`

```bash
cd /home/shenss/python/RecSys
uv sync
uv run python - <<'PY'
import torch
print(torch.__version__, torch.version.cuda, torch.cuda.is_available())
print(torch.cuda.get_device_name(0))
PY
```

如果输出中 `torch.cuda.is_available()` 为 `True`，并且设备名为 `NVIDIA GeForce GTX 1070 Ti`，说明 GPU 环境可用。

如果看到类似警告：

```text
warning: `VIRTUAL_ENV=/home/shenss/python/LearnPyTorch/RecSys/.venv` does not match the project environment path `.venv`
```

说明当前 shell 仍激活着迁移前的旧虚拟环境。处理方式：

```fish
deactivate
cd /home/shenss/python/RecSys
uv sync
source .venv/bin/activate.fish
```

也可以不手动激活虚拟环境，直接在 `RecSys` 目录中使用 `uv run ...`。此时 uv 会使用当前项目的 `.venv`。

## 数据

项目使用 MovieLens 1M 原始数据文件：

- `ml-1m/ratings.dat`
- `ml-1m/movies.dat`
- `ml-1m/users.dat`

数据处理策略：

- 将评分 `>= 4` 的记录视为用户正反馈。
- 使用 Polars 解析 MovieLens 的 `::` 分隔数据文件。
- 按时间戳为每个用户保留最后一个正反馈作为测试样本。
- 训练时为每个正样本采样用户未喜欢过的电影作为负样本。
- 评估指标使用 `Recall@K` 和 `NDCG@K`。

## 模型

`NeuralMovieRecommender` 包含以下输入特征：

- 用户 ID embedding
- 电影 ID embedding
- 电影类型 multi-hot 特征
- 用户性别、年龄、职业 embedding
- MLP 打分网络

训练目标为二分类排序任务，损失函数为 `BCEWithLogitsLoss`。

## 快速验证

```bash
uv run python train.py \
  --epochs 1 \
  --max-users 200 \
  --max-movies 500 \
  --eval-negatives 20 \
  --top-k 5 \
  --batch-size 512
```

该命令会使用部分用户和电影跑 1 个 epoch，快速验证数据加载、训练、评估和推荐输出是否正常。

## 完整训练

```bash
uv run python train.py \
  --epochs 5 \
  --batch-size 2048 \
  --negative-samples 4 \
  --eval-negatives 100 \
  --top-k 10 \
  --checkpoint checkpoints/ncf.pt
```

常用参数：

- `--epochs`：训练轮数
- `--batch-size`：批大小
- `--negative-samples`：每个正样本对应的负样本数量
- `--eval-negatives`：评估时采样的负样本数量
- `--top-k`：推荐和评估的 K 值
- `--recommend-user`：要生成推荐的 MovieLens 用户 ID
- `--checkpoint`：模型保存路径
- `--device`：可选 `auto`、`cpu` 或 `cuda`

## 项目结构

```text
RecSys/
├── data.py              # 数据读取、编码、切分和负采样
├── metrics.py           # Recall@K 和 NDCG@K
├── model.py             # Neural Collaborative Filtering 模型
├── train.py             # 训练、评估和推荐 CLI
├── tests/               # 单元测试
├── ml-1m/               # MovieLens 1M 数据
├── pyproject.toml       # 独立 uv 项目配置
└── uv.lock              # 独立锁文件
```

旧的探索 notebook 已移除，项目代码只保留当前训练与评估流程需要的实现。

更完整的模块边界、数据流和模型说明见 [docs/architecture.md](docs/architecture.md)。

完整训练记录和测试样例见 [docs/training-results.md](docs/training-results.md)。

## 代码检查

```bash
uv run python -m unittest tests.test_recsys -v
uv run ruff check .
uv run ty check .
```

本项目没有前端或后端 Web UI，因此不需要 Playwright 测试。

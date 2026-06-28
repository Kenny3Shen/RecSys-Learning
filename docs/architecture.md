# RecSys 架构说明

本文档说明 `RecSys` 的模块边界、数据流、模型结构和运行方式。项目是一个独立 uv Python 项目，入口目录为 `/home/shenss/python/RecSys`。

## 目标

基于 MovieLens 1M 数据集训练一个深度学习电影推荐模型，并提供可重复运行的训练、评估和 Top-K 推荐命令。

## 模块边界

```text
RecSys/
├── data.py              # 数据读取、Polars 解析、特征编码、留一切分、负采样
├── model.py             # NeuralMovieRecommender 模型
├── metrics.py           # Recall@K 和 NDCG@K
├── train.py             # CLI、训练循环、评估、推荐、checkpoint 保存
├── tests/               # 单元测试
├── ml-1m/               # MovieLens 1M 原始数据
├── pyproject.toml       # 独立 uv 项目配置
└── uv.lock              # 锁定依赖
```

## 数据流

1. `load_movielens_frames()` 使用 Polars 按行读取 `ratings.dat`、`movies.dat`、`users.dat`。
2. MovieLens 文件使用多字符分隔符 `::`，因此不能直接用单字符 CSV 分隔符读取；实现中先读整行，再用 Polars 字符串表达式 `str.split_exact("::", ...)` 拆分字段。
3. `load_movielens_1m()` 将 Polars DataFrame 转成 `Interaction`、`MovieInfo`、`UserInfo` 三类不可变数据对象。
4. `build_dataset()` 将原始用户 ID 和电影 ID 编码为连续整数 ID，构建电影类型 multi-hot 特征和用户人口统计特征。
5. 评分 `>= 4` 被视为正反馈。对每个至少有两个正反馈的用户，按时间戳保留最后一个正反馈作为测试样本，其余正反馈用于训练。
6. `make_training_samples()` 为每个训练正样本采样用户没有正反馈过的电影作为负样本。

## 模型结构

`NeuralMovieRecommender` 是一个 Neural Collaborative Filtering 风格的排序模型。输入特征包括：

- 用户 ID embedding
- 电影 ID embedding
- 电影类型 multi-hot 特征
- 用户性别 embedding
- 用户年龄 embedding
- 用户职业 embedding

这些特征拼接后输入 MLP，输出一个 logit。训练时使用 `BCEWithLogitsLoss`，把正反馈样本标为 `1.0`，负采样样本标为 `0.0`。

## 评估与推荐

`evaluate_model()` 对每个留出的测试正样本采样若干未交互电影作为候选集，模型对候选电影打分后计算：

- `Recall@K`
- `NDCG@K`

`recommend_movies()` 会过滤用户已正反馈过的电影，只从未看过或未喜欢过的候选电影中返回 Top-K 推荐。

## 运行环境

项目固定使用 PyTorch CUDA 11.8 wheel，以兼容 WSL2 下的 GTX 1070 Ti：

```bash
cd /home/shenss/python/RecSys
uv sync
uv run python train.py --epochs 1 --max-users 200 --max-movies 500 --top-k 5
```

如果 shell 中仍激活旧路径的虚拟环境，先执行 `deactivate`，再进入当前项目目录使用 `uv run` 或激活当前 `.venv`。


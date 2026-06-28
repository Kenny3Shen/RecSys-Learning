# 完整训练与测试结果

记录时间：2026-06-29

## 训练环境

- 项目目录：`/home/shenss/python/RecSys`
- Python 环境：uv 管理的 `.venv`
- 深度学习框架：`torch==2.7.1+cu118`
- 数据处理：`polars==1.42.0`
- GPU：NVIDIA GeForce GTX 1070 Ti
- CUDA：11.8

## 完整训练命令

```bash
uv run python train.py \
  --epochs 5 \
  --batch-size 2048 \
  --negative-samples 4 \
  --eval-negatives 100 \
  --top-k 10 \
  --checkpoint checkpoints/ncf.pt
```

## 训练结果

```text
Epoch 01/5 loss=0.3664
Epoch 02/5 loss=0.3219
Epoch 03/5 loss=0.3131
Epoch 04/5 loss=0.3048
Epoch 05/5 loss=0.2984
Evaluation: Recall@10=0.5327 NDCG@10=0.2889
Saved checkpoint: checkpoints/ncf.pt
```

checkpoint 文件：

```text
checkpoints/ncf.pt  1.4M
```

## 推荐样例

训练完成后，对 MovieLens 用户 `1` 生成 Top-10 推荐：

```text
01. 2396 | Shakespeare in Love (1998) | score=0.9449
02. 2081 | Little Mermaid, The (1989) | score=0.9324
03. 2080 | Lady and the Tramp (1955) | score=0.9190
04. 364 | Lion King, The (1994) | score=0.9180
05. 34 | Babe (1995) | score=0.9168
06. 2858 | American Beauty (1999) | score=0.9154
07. 551 | Nightmare Before Christmas, The (1993) | score=0.9114
08. 1265 | Groundhog Day (1993) | score=0.9109
09. 1307 | When Harry Met Sally... (1989) | score=0.9045
10. 1197 | Princess Bride, The (1987) | score=0.9037
```

## 测试命令

```bash
uv run python -m unittest tests.test_recsys -v
uv run ruff check .
uv run ty check .
```

## 测试结果

```text
Ran 10 tests in 0.025s
OK

ruff: All checks passed!
ty: All checks passed!
```

测试覆盖样例：

- `test_load_movielens_frames_returns_polars_dataframes`：验证 MovieLens 文件通过 Polars DataFrame 读取。
- `test_build_dataset_holds_out_latest_positive_per_user`：验证每个用户最新正反馈被留作测试样本。
- `test_negative_sampling_excludes_known_positive_movies`：验证负采样不会抽到用户已正反馈电影。
- `test_recommendation_candidates_filter_seen_movies`：验证推荐候选集过滤已看过或已喜欢电影。
- `test_model_scores_user_movie_pairs`：验证模型可以对用户-电影 pair 输出打分。


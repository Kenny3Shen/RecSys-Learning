# RecSys Deep Movie Recommendation Design

Complete `RecSys` as a standalone runnable MovieLens 1M movie recommendation project using PyTorch. The project trains a Neural Collaborative Filtering model, evaluates top-k ranking quality, and generates movie recommendations for a user from the bundled `ml-1m` data.

The implementation is a command-line workflow. Ratings of 4 or 5 are treated as positive implicit feedback. Training uses sampled negative movies that each user has not rated positively. Evaluation uses a leave-one-out split with `Recall@K` and `NDCG@K`.

The implementation is split into data parsing, model, metrics, training CLI, tests, and README documentation.

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from data import (
    EncodedMovieLens,
    Interaction,
    MovieInfo,
    TrainingSamples,
    UserInfo,
    build_dataset,
    build_recommendation_candidates,
    load_movielens_1m,
    make_training_samples,
)
from metrics import ndcg_at_k, recall_at_k
from model import NeuralMovieRecommender


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = resolve_device(args.device)

    ratings, movies, users = load_movielens_1m(args.data_dir)
    ratings, movies, users = apply_limits(
        ratings,
        movies,
        users,
        max_users=args.max_users,
        max_movies=args.max_movies,
    )
    dataset = build_dataset(ratings, movies, users, min_rating=args.min_rating)
    samples = make_training_samples(
        dataset,
        negatives_per_positive=args.negative_samples,
        seed=args.seed,
    )
    if len(samples.labels) == 0:
        raise RuntimeError("No training samples were built. Lower --min-rating or remove limits.")

    model = NeuralMovieRecommender(
        num_users=dataset.num_users,
        num_movies=dataset.num_movies,
        num_genres=dataset.num_genres,
        num_genders=dataset.num_genders,
        num_ages=dataset.num_ages,
        num_occupations=dataset.num_occupations,
        embedding_dim=args.embedding_dim,
        hidden_dims=tuple(args.hidden_dims),
        dropout=args.dropout,
    ).to(device)

    train_model(model, dataset, samples, args, device)
    recall, ndcg = evaluate_model(
        model,
        dataset,
        k=args.top_k,
        eval_negatives=args.eval_negatives,
        seed=args.seed,
        device=device,
    )
    print(f"Evaluation: Recall@{args.top_k}={recall:.4f} NDCG@{args.top_k}={ndcg:.4f}")

    if args.checkpoint:
        save_checkpoint(model, dataset, args.checkpoint)
        print(f"Saved checkpoint: {args.checkpoint}")

    recommendations = recommend_movies(
        model,
        dataset,
        raw_user_id=args.recommend_user,
        top_k=args.top_k,
        device=device,
    )
    print(f"Top-{args.top_k} recommendations for user {args.recommend_user}:")
    for rank, (movie_id, title, score) in enumerate(recommendations, start=1):
        print(f"{rank:02d}. {movie_id} | {title} | score={score:.4f}")


def parse_args() -> argparse.Namespace:
    default_data_dir = Path(__file__).resolve().parent / "ml-1m"
    parser = argparse.ArgumentParser(description="Train a PyTorch NCF model on MovieLens 1M.")
    parser.add_argument("--data-dir", type=Path, default=default_data_dir)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--embedding-dim", type=int, default=32)
    parser.add_argument("--hidden-dims", type=int, nargs="+", default=[128, 64])
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--negative-samples", type=int, default=4)
    parser.add_argument("--eval-negatives", type=int, default=100)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--min-rating", type=float, default=4.0)
    parser.add_argument("--recommend-user", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--max-users", type=int, default=None)
    parser.add_argument("--max-movies", type=int, default=None)
    return parser.parse_args()


def apply_limits(
    ratings: list[Interaction],
    movies: list[MovieInfo],
    users: list[UserInfo],
    *,
    max_users: int | None,
    max_movies: int | None,
) -> tuple[list[Interaction], list[MovieInfo], list[UserInfo]]:
    if max_users is not None:
        users = sorted(users, key=lambda item: item.user_id)[:max_users]
    allowed_users = {user.user_id for user in users}

    if max_movies is not None:
        movie_activity = _movie_activity(ratings)
        movies = sorted(movies, key=lambda item: (-movie_activity.get(item.movie_id, 0), item.movie_id))[
            :max_movies
        ]
    allowed_movies = {movie.movie_id for movie in movies}

    ratings = [
        rating
        for rating in ratings
        if rating.user_id in allowed_users and rating.movie_id in allowed_movies
    ]
    return ratings, movies, users


def train_model(
    model: NeuralMovieRecommender,
    dataset: EncodedMovieLens,
    samples: TrainingSamples,
    args: argparse.Namespace,
    device: torch.device,
) -> None:
    user_ids = torch.as_tensor(samples.user_ids, dtype=torch.long)
    movie_ids = torch.as_tensor(samples.movie_ids, dtype=torch.long)
    labels = torch.as_tensor(samples.labels, dtype=torch.float32)
    loader = DataLoader(TensorDataset(user_ids, movie_ids, labels), batch_size=args.batch_size, shuffle=True)
    movie_genres, user_genders, user_ages, user_occupations = feature_tensors(dataset, device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        total_count = 0
        for batch_users, batch_movies, batch_labels in loader:
            batch_users = batch_users.to(device)
            batch_movies = batch_movies.to(device)
            batch_labels = batch_labels.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(
                user_ids=batch_users,
                movie_ids=batch_movies,
                movie_genres=movie_genres[batch_movies],
                user_genders=user_genders[batch_users],
                user_ages=user_ages[batch_users],
                user_occupations=user_occupations[batch_users],
            )
            loss = criterion(logits, batch_labels)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(batch_labels)
            total_count += len(batch_labels)
        print(f"Epoch {epoch:02d}/{args.epochs} loss={total_loss / total_count:.4f}")


def evaluate_model(
    model: NeuralMovieRecommender,
    dataset: EncodedMovieLens,
    *,
    k: int,
    eval_negatives: int,
    seed: int,
    device: torch.device,
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    movie_genres, user_genders, user_ages, user_occupations = feature_tensors(dataset, device)
    recalls: list[float] = []
    ndcgs: list[float] = []
    model.eval()
    with torch.no_grad():
        for user_idx, positive_movie in dataset.test_pairs.items():
            # Rank one held-out positive against sampled unseen negatives.
            negative_candidates = [
                movie_idx
                for movie_idx in range(dataset.num_movies)
                if movie_idx not in dataset.positives_by_user[user_idx]
            ]
            if not negative_candidates:
                continue
            sample_size = min(eval_negatives, len(negative_candidates))
            sampled_negatives = rng.choice(
                np.array(negative_candidates, dtype=np.int64),
                size=sample_size,
                replace=False,
            ).tolist()
            candidate_movies = sampled_negatives + [positive_movie]
            scores = score_candidates(
                model,
                user_idx,
                candidate_movies,
                movie_genres,
                user_genders,
                user_ages,
                user_occupations,
                device,
            )
            ranked = [
                movie
                for movie, _score in sorted(
                    zip(candidate_movies, scores, strict=True),
                    key=lambda item: item[1],
                    reverse=True,
                )
            ]
            recalls.append(recall_at_k(ranked, {positive_movie}, k))
            ndcgs.append(ndcg_at_k(ranked, {positive_movie}, k))

    if not recalls:
        return 0.0, 0.0
    return float(np.mean(recalls)), float(np.mean(ndcgs))


def recommend_movies(
    model: NeuralMovieRecommender,
    dataset: EncodedMovieLens,
    *,
    raw_user_id: int,
    top_k: int,
    device: torch.device,
) -> list[tuple[int, str, float]]:
    user_idx = dataset.user_to_index.get(raw_user_id)
    if user_idx is None:
        user_idx = next(iter(dataset.test_pairs), 0)
        raw_user_id = dataset.index_to_user[user_idx]
        print(f"Requested user was not found; using user {raw_user_id}.")

    candidate_movies = build_recommendation_candidates(dataset, raw_user_id)
    if not candidate_movies:
        return []

    # Score every unseen movie for this user, then return the highest probabilities.
    movie_genres, user_genders, user_ages, user_occupations = feature_tensors(dataset, device)
    model.eval()
    with torch.no_grad():
        scores = score_candidates(
            model,
            user_idx,
            candidate_movies,
            movie_genres,
            user_genders,
            user_ages,
            user_occupations,
            device,
        )
    ranked = sorted(zip(candidate_movies, scores, strict=True), key=lambda item: item[1], reverse=True)
    return [
        (dataset.index_to_movie[movie_idx], dataset.movie_titles[movie_idx], score)
        for movie_idx, score in ranked[:top_k]
    ]


def score_candidates(
    model: NeuralMovieRecommender,
    user_idx: int,
    candidate_movies: list[int],
    movie_genres: torch.Tensor,
    user_genders: torch.Tensor,
    user_ages: torch.Tensor,
    user_occupations: torch.Tensor,
    device: torch.device,
) -> list[float]:
    movie_tensor = torch.as_tensor(candidate_movies, dtype=torch.long, device=device)
    user_tensor = torch.full_like(movie_tensor, fill_value=user_idx)
    logits = model(
        user_ids=user_tensor,
        movie_ids=movie_tensor,
        movie_genres=movie_genres[movie_tensor],
        user_genders=user_genders[user_tensor],
        user_ages=user_ages[user_tensor],
        user_occupations=user_occupations[user_tensor],
    )
    return torch.sigmoid(logits).detach().cpu().tolist()


def feature_tensors(
    dataset: EncodedMovieLens,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    movie_genres = torch.as_tensor(dataset.movie_genres, dtype=torch.float32, device=device)
    user_genders = torch.as_tensor(dataset.user_genders, dtype=torch.long, device=device)
    user_ages = torch.as_tensor(dataset.user_ages, dtype=torch.long, device=device)
    user_occupations = torch.as_tensor(dataset.user_occupations, dtype=torch.long, device=device)
    return movie_genres, user_genders, user_ages, user_occupations


def save_checkpoint(model: NeuralMovieRecommender, dataset: EncodedMovieLens, checkpoint_path: Path) -> None:
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "num_users": dataset.num_users,
            "num_movies": dataset.num_movies,
            "num_genres": dataset.num_genres,
            "num_genders": dataset.num_genders,
            "num_ages": dataset.num_ages,
            "num_occupations": dataset.num_occupations,
        },
        checkpoint_path,
    )


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(requested_device: str) -> torch.device:
    if requested_device != "auto":
        return torch.device(requested_device)
    if not torch.cuda.is_available():
        return torch.device("cpu")
    try:
        # Some WSL2 systems expose CUDA even when the installed wheel cannot run kernels.
        probe = torch.tensor([1.0], device="cuda")
        _ = probe + 1.0
    except RuntimeError as exc:
        print(f"CUDA is visible but unusable ({exc}); falling back to CPU.")
        return torch.device("cpu")
    return torch.device("cuda")


def _movie_activity(ratings: list[Interaction]) -> dict[int, int]:
    activity: dict[int, int] = {}
    for rating in ratings:
        activity[rating.movie_id] = activity.get(rating.movie_id, 0) + 1
    return activity


if __name__ == "__main__":
    main()

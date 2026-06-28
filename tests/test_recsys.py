from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import polars as pl
import torch

from data import (
    Interaction,
    MovieInfo,
    UserInfo,
    build_dataset,
    build_recommendation_candidates,
    load_movielens_frames,
    load_movielens_1m,
    make_training_samples,
)
from metrics import ndcg_at_k, recall_at_k
from model import NeuralMovieRecommender
from train import resolve_device


class RecSysDataTests(unittest.TestCase):
    def test_load_movielens_uses_double_colon_delimiter(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            data_dir = _write_tiny_movielens_files(Path(tmp_dir))

            ratings, movies, users = load_movielens_1m(data_dir)

        self.assertEqual(ratings[0], Interaction(1, 10, 5.0, 100))
        self.assertEqual(movies[0].genres, ("Animation", "Children's", "Comedy"))
        self.assertEqual(users[0], UserInfo(1, "F", 25, 10, "48067"))

    def test_load_movielens_frames_returns_polars_dataframes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            data_dir = _write_tiny_movielens_files(Path(tmp_dir))

            ratings, movies, users = load_movielens_frames(data_dir)

        self.assertIsInstance(ratings, pl.DataFrame)
        self.assertIsInstance(movies, pl.DataFrame)
        self.assertIsInstance(users, pl.DataFrame)
        self.assertEqual(ratings.columns, ["user_id", "movie_id", "rating", "timestamp"])
        self.assertEqual(movies["genres"].to_list()[0], ["Animation", "Children's", "Comedy"])

    def test_build_dataset_holds_out_latest_positive_per_user(self) -> None:
        dataset = _tiny_dataset()
        user_1 = dataset.user_to_index[1]
        user_2 = dataset.user_to_index[2]
        movie_10 = dataset.movie_to_index[10]
        movie_11 = dataset.movie_to_index[11]
        movie_12 = dataset.movie_to_index[12]
        self.assertIn((user_1, movie_10), dataset.train_pairs)
        self.assertEqual(dataset.test_pairs[user_1], movie_11)
        self.assertEqual(dataset.test_pairs[user_2], movie_12)
        self.assertNotIn((user_1, movie_11), dataset.train_pairs)
        self.assertNotIn(movie_12, dataset.positives_by_user[user_1])

    def test_negative_sampling_excludes_known_positive_movies(self) -> None:
        dataset = _tiny_dataset()
        samples = make_training_samples(dataset, negatives_per_positive=2, seed=7)

        for user_id, movie_id, label in zip(samples.user_ids, samples.movie_ids, samples.labels, strict=True):
            if label == 0.0:
                self.assertNotIn(int(movie_id), dataset.positives_by_user[int(user_id)])

    def test_recommendation_candidates_filter_seen_movies(self) -> None:
        dataset = _tiny_dataset()
        candidates = build_recommendation_candidates(dataset, raw_user_id=1)
        raw_candidates = {dataset.index_to_movie[idx] for idx in candidates}
        self.assertEqual(raw_candidates, {12, 13})


class RecSysMetricTests(unittest.TestCase):
    def test_recall_and_ndcg_at_k(self) -> None:
        ranked_items = [4, 3, 2, 1]
        relevant_items = {2, 5}
        ideal_dcg = 1.0 + (1.0 / math.log2(3.0))

        self.assertEqual(recall_at_k(ranked_items, relevant_items, k=3), 0.5)
        self.assertTrue(
            math.isclose(ndcg_at_k(ranked_items, relevant_items, k=3), (1.0 / math.log2(4.0)) / ideal_dcg)
        )

    def test_metrics_handle_empty_relevant_items(self) -> None:
        self.assertEqual(recall_at_k([1, 2, 3], set(), k=3), 0.0)
        self.assertEqual(ndcg_at_k([1, 2, 3], set(), k=3), 0.0)


class RecSysShapeTests(unittest.TestCase):
    def test_training_samples_are_numpy_arrays(self) -> None:
        dataset = _tiny_dataset()
        samples = make_training_samples(dataset, negatives_per_positive=1, seed=0)

        self.assertIsInstance(samples.user_ids, np.ndarray)
        self.assertEqual(samples.user_ids.dtype, np.int64)
        self.assertEqual(samples.labels.dtype, np.float32)
        self.assertEqual(len(samples.user_ids), len(dataset.train_pairs) * 2)

    def test_model_scores_user_movie_pairs(self) -> None:
        model = NeuralMovieRecommender(
            num_users=3,
            num_movies=5,
            num_genres=4,
            num_genders=2,
            num_ages=3,
            num_occupations=4,
            embedding_dim=8,
            hidden_dims=(16, 8),
        )
        scores = model(
            user_ids=torch.tensor([0, 1], dtype=torch.long),
            movie_ids=torch.tensor([2, 3], dtype=torch.long),
            movie_genres=torch.zeros((2, 4), dtype=torch.float32),
            user_genders=torch.tensor([0, 1], dtype=torch.long),
            user_ages=torch.tensor([1, 2], dtype=torch.long),
            user_occupations=torch.tensor([3, 0], dtype=torch.long),
        )

        self.assertEqual(tuple(scores.shape), (2,))

    def test_resolve_device_honors_explicit_cpu(self) -> None:
        self.assertEqual(resolve_device("cpu").type, "cpu")


def _tiny_dataset():
    ratings = [
        Interaction(1, 10, 5.0, 100),
        Interaction(1, 11, 4.0, 200),
        Interaction(1, 12, 2.0, 300),
        Interaction(2, 10, 4.0, 100),
        Interaction(2, 12, 5.0, 400),
    ]
    movies = [
        MovieInfo(10, "Toy Story", ("Animation", "Comedy")),
        MovieInfo(11, "Heat", ("Action",)),
        MovieInfo(12, "Casino", ("Crime",)),
        MovieInfo(13, "Babe", ("Children's",)),
    ]
    users = [
        UserInfo(1, "F", 25, 10, "48067"),
        UserInfo(2, "M", 35, 20, "10001"),
    ]
    return build_dataset(ratings, movies, users, min_rating=4.0)


def _write_tiny_movielens_files(data_dir: Path) -> Path:
    (data_dir / "ratings.dat").write_text("1::10::5::100\n1::11::3::101\n", encoding="latin-1")
    (data_dir / "movies.dat").write_text(
        "10::Toy Story (1995)::Animation|Children's|Comedy\n"
        "11::Heat (1995)::Action|Crime|Thriller\n",
        encoding="latin-1",
    )
    (data_dir / "users.dat").write_text("1::F::25::10::48067\n", encoding="latin-1")
    return data_dir


if __name__ == "__main__":
    unittest.main()

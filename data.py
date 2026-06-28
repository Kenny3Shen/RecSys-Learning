from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt
import polars as pl


@dataclass(frozen=True)
class Interaction:
    user_id: int
    movie_id: int
    rating: float
    timestamp: int


@dataclass(frozen=True)
class MovieInfo:
    movie_id: int
    title: str
    genres: tuple[str, ...]


@dataclass(frozen=True)
class UserInfo:
    user_id: int
    gender: str
    age: int
    occupation: int
    zip_code: str


@dataclass(frozen=True)
class EncodedMovieLens:
    user_to_index: dict[int, int]
    index_to_user: list[int]
    movie_to_index: dict[int, int]
    index_to_movie: list[int]
    movie_titles: list[str]
    genre_to_index: dict[str, int]
    movie_genres: npt.NDArray[np.float32]
    gender_to_index: dict[str, int]
    user_genders: npt.NDArray[np.int64]
    age_to_index: dict[int, int]
    user_ages: npt.NDArray[np.int64]
    occupation_to_index: dict[int, int]
    user_occupations: npt.NDArray[np.int64]
    train_pairs: list[tuple[int, int]]
    test_pairs: dict[int, int]
    positives_by_user: dict[int, set[int]]

    @property
    def num_users(self) -> int:
        return len(self.index_to_user)

    @property
    def num_movies(self) -> int:
        return len(self.index_to_movie)

    @property
    def num_genres(self) -> int:
        return len(self.genre_to_index)

    @property
    def num_genders(self) -> int:
        return len(self.gender_to_index)

    @property
    def num_ages(self) -> int:
        return len(self.age_to_index)

    @property
    def num_occupations(self) -> int:
        return len(self.occupation_to_index)


@dataclass(frozen=True)
class TrainingSamples:
    user_ids: npt.NDArray[np.int64]
    movie_ids: npt.NDArray[np.int64]
    labels: npt.NDArray[np.float32]


def load_movielens_1m(data_dir: str | Path) -> tuple[list[Interaction], list[MovieInfo], list[UserInfo]]:
    """Load MovieLens frames and expose them as small immutable records."""
    ratings_frame, movies_frame, users_frame = load_movielens_frames(data_dir)
    ratings = [
        Interaction(
            user_id=int(row["user_id"]),
            movie_id=int(row["movie_id"]),
            rating=float(row["rating"]),
            timestamp=int(row["timestamp"]),
        )
        for row in ratings_frame.iter_rows(named=True)
    ]
    movies = [
        MovieInfo(
            movie_id=int(row["movie_id"]),
            title=str(row["title"]),
            genres=tuple(row["genres"]),
        )
        for row in movies_frame.iter_rows(named=True)
    ]
    users = [
        UserInfo(
            user_id=int(row["user_id"]),
            gender=str(row["gender"]),
            age=int(row["age"]),
            occupation=int(row["occupation"]),
            zip_code=str(row["zip_code"]),
        )
        for row in users_frame.iter_rows(named=True)
    ]
    return ratings, movies, users


def load_movielens_frames(data_dir: str | Path) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Read the three MovieLens 1M files into Polars DataFrames."""
    path = Path(data_dir)
    ratings_path = path / "ratings.dat"
    movies_path = path / "movies.dat"
    users_path = path / "users.dat"
    missing = [p.name for p in (ratings_path, movies_path, users_path) if not p.exists()]
    if missing:
        names = ", ".join(missing)
        raise FileNotFoundError(f"MovieLens 1M files missing in {path}: {names}")

    ratings = _load_ratings_frame(ratings_path)
    movies = _load_movies_frame(movies_path)
    users = _load_users_frame(users_path)
    return ratings, movies, users


def build_dataset(
    ratings: list[Interaction],
    movies: list[MovieInfo],
    users: list[UserInfo],
    *,
    min_rating: float = 4.0,
) -> EncodedMovieLens:
    index_to_user = sorted(user.user_id for user in users)
    user_to_index = {raw_id: idx for idx, raw_id in enumerate(index_to_user)}
    index_to_movie = sorted(movie.movie_id for movie in movies)
    movie_to_index = {raw_id: idx for idx, raw_id in enumerate(index_to_movie)}

    user_by_id = {user.user_id: user for user in users}
    movie_by_id = {movie.movie_id: movie for movie in movies}
    genres = sorted({genre for movie in movies for genre in movie.genres})
    genre_to_index = {genre: idx for idx, genre in enumerate(genres)}

    movie_titles = []
    movie_genres = np.zeros((len(index_to_movie), len(genre_to_index)), dtype=np.float32)
    for movie_idx, raw_movie_id in enumerate(index_to_movie):
        movie = movie_by_id[raw_movie_id]
        movie_titles.append(movie.title)
        for genre in movie.genres:
            movie_genres[movie_idx, genre_to_index[genre]] = 1.0

    genders = sorted({user.gender for user in users})
    ages = sorted({user.age for user in users})
    occupations = sorted({user.occupation for user in users})
    gender_to_index = {gender: idx for idx, gender in enumerate(genders)}
    age_to_index = {age: idx for idx, age in enumerate(ages)}
    occupation_to_index = {occupation: idx for idx, occupation in enumerate(occupations)}
    user_genders = np.zeros(len(index_to_user), dtype=np.int64)
    user_ages = np.zeros(len(index_to_user), dtype=np.int64)
    user_occupations = np.zeros(len(index_to_user), dtype=np.int64)
    for user_idx, raw_user_id in enumerate(index_to_user):
        user = user_by_id[raw_user_id]
        user_genders[user_idx] = gender_to_index[user.gender]
        user_ages[user_idx] = age_to_index[user.age]
        user_occupations[user_idx] = occupation_to_index[user.occupation]

    positives_by_raw_user: dict[int, list[Interaction]] = {}
    for rating in ratings:
        if (
            rating.rating >= min_rating
            and rating.user_id in user_to_index
            and rating.movie_id in movie_to_index
        ):
            positives_by_raw_user.setdefault(rating.user_id, []).append(rating)

    train_pairs: list[tuple[int, int]] = []
    test_pairs: dict[int, int] = {}
    positives_by_user: dict[int, set[int]] = {idx: set() for idx in range(len(index_to_user))}
    for raw_user_id, interactions in positives_by_raw_user.items():
        interactions.sort(key=lambda item: item.timestamp)
        user_idx = user_to_index[raw_user_id]
        encoded_movies = [movie_to_index[item.movie_id] for item in interactions]
        positives_by_user[user_idx].update(encoded_movies)
        if len(encoded_movies) >= 2:
            # Leave-one-out evaluation: latest positive event is held out per user.
            test_pairs[user_idx] = encoded_movies[-1]
            train_movies = encoded_movies[:-1]
        else:
            train_movies = encoded_movies
        train_pairs.extend((user_idx, movie_idx) for movie_idx in train_movies)

    return EncodedMovieLens(
        user_to_index=user_to_index,
        index_to_user=index_to_user,
        movie_to_index=movie_to_index,
        index_to_movie=index_to_movie,
        movie_titles=movie_titles,
        genre_to_index=genre_to_index,
        movie_genres=movie_genres,
        gender_to_index=gender_to_index,
        user_genders=user_genders,
        age_to_index=age_to_index,
        user_ages=user_ages,
        occupation_to_index=occupation_to_index,
        user_occupations=user_occupations,
        train_pairs=train_pairs,
        test_pairs=test_pairs,
        positives_by_user=positives_by_user,
    )


def make_training_samples(
    dataset: EncodedMovieLens,
    *,
    negatives_per_positive: int = 4,
    seed: int = 42,
) -> TrainingSamples:
    rng = np.random.default_rng(seed)
    all_movies = np.arange(dataset.num_movies, dtype=np.int64)
    user_ids: list[int] = []
    movie_ids: list[int] = []
    labels: list[float] = []

    for user_idx, positive_movie_idx in dataset.train_pairs:
        user_ids.append(user_idx)
        movie_ids.append(positive_movie_idx)
        labels.append(1.0)

        forbidden = dataset.positives_by_user[user_idx]
        # Sample only from movies the user has no positive feedback for.
        candidates = np.array(
            [movie_idx for movie_idx in all_movies if int(movie_idx) not in forbidden],
            dtype=np.int64,
        )
        if len(candidates) == 0 or negatives_per_positive <= 0:
            continue

        replace = len(candidates) < negatives_per_positive
        sampled = rng.choice(candidates, size=negatives_per_positive, replace=replace)
        for negative_movie_idx in sampled:
            user_ids.append(user_idx)
            movie_ids.append(int(negative_movie_idx))
            labels.append(0.0)

    return TrainingSamples(
        user_ids=np.array(user_ids, dtype=np.int64),
        movie_ids=np.array(movie_ids, dtype=np.int64),
        labels=np.array(labels, dtype=np.float32),
    )


def build_recommendation_candidates(dataset: EncodedMovieLens, raw_user_id: int) -> list[int]:
    if raw_user_id not in dataset.user_to_index:
        raise KeyError(f"Unknown MovieLens user id: {raw_user_id}")
    user_idx = dataset.user_to_index[raw_user_id]
    seen = dataset.positives_by_user[user_idx]
    return [movie_idx for movie_idx in range(dataset.num_movies) if movie_idx not in seen]


def _load_ratings_frame(path: Path) -> pl.DataFrame:
    return (
        _read_split_file(path, fields=4)
        .select(
            pl.col("field_0").cast(pl.Int64).alias("user_id"),
            pl.col("field_1").cast(pl.Int64).alias("movie_id"),
            pl.col("field_2").cast(pl.Float32).alias("rating"),
            pl.col("field_3").cast(pl.Int64).alias("timestamp"),
        )
        .sort(["user_id", "timestamp", "movie_id"])
    )


def _load_movies_frame(path: Path) -> pl.DataFrame:
    return _read_split_file(path, fields=3).select(
        pl.col("field_0").cast(pl.Int64).alias("movie_id"),
        pl.col("field_1").alias("title"),
        pl.col("field_2").str.split("|").alias("genres"),
    )


def _load_users_frame(path: Path) -> pl.DataFrame:
    return _read_split_file(path, fields=5).select(
        pl.col("field_0").cast(pl.Int64).alias("user_id"),
        pl.col("field_1").alias("gender"),
        pl.col("field_2").cast(pl.Int64).alias("age"),
        pl.col("field_3").cast(pl.Int64).alias("occupation"),
        pl.col("field_4").alias("zip_code"),
    )


def _read_split_file(path: Path, *, fields: int) -> pl.DataFrame:
    lines = path.read_text(encoding="latin-1").splitlines()
    # MovieLens uses a multi-character separator, so split whole lines in Polars.
    return (
        pl.DataFrame({"line": lines})
        .with_columns(pl.col("line").str.split_exact("::", fields - 1).alias("fields"))
        .unnest("fields")
        .drop("line")
    )

from __future__ import annotations

import torch
from torch import nn


class NeuralMovieRecommender(nn.Module):
    def __init__(
        self,
        *,
        num_users: int,
        num_movies: int,
        num_genres: int,
        num_genders: int,
        num_ages: int,
        num_occupations: int,
        embedding_dim: int = 32,
        hidden_dims: tuple[int, ...] = (128, 64),
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.user_embedding = nn.Embedding(num_users, embedding_dim)
        self.movie_embedding = nn.Embedding(num_movies, embedding_dim)
        self.gender_embedding = nn.Embedding(num_genders, embedding_dim)
        self.age_embedding = nn.Embedding(num_ages, embedding_dim)
        self.occupation_embedding = nn.Embedding(num_occupations, embedding_dim)

        input_dim = (embedding_dim * 5) + num_genres
        layers: list[nn.Module] = []
        for hidden_dim in hidden_dims:
            # A compact MLP is enough for this ranking baseline and keeps training fast.
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(nn.ReLU())
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
            input_dim = hidden_dim
        layers.append(nn.Linear(input_dim, 1))
        self.scorer = nn.Sequential(*layers)

    def forward(
        self,
        *,
        user_ids: torch.Tensor,
        movie_ids: torch.Tensor,
        movie_genres: torch.Tensor,
        user_genders: torch.Tensor,
        user_ages: torch.Tensor,
        user_occupations: torch.Tensor,
    ) -> torch.Tensor:
        """Return one relevance logit for each user/movie pair in the batch."""
        features = torch.cat(
            [
                self.user_embedding(user_ids),
                self.movie_embedding(movie_ids),
                movie_genres,
                self.gender_embedding(user_genders),
                self.age_embedding(user_ages),
                self.occupation_embedding(user_occupations),
            ],
            dim=1,
        )
        return self.scorer(features).squeeze(-1)

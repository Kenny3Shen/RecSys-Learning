# RecSys Deep Movie Recommendation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a complete standalone PyTorch MovieLens 1M recommendation workflow under `RecSys`.

**Architecture:** Parse MovieLens data into typed structures, train a Neural Collaborative Filtering model with user/movie/features, evaluate top-k ranking, and expose a CLI for train/evaluate/recommend.

**Tech Stack:** Python 3.12, PyTorch, NumPy, unittest, uv, ruff, ty.

---

- [x] Add data parsing, feature encoding, leave-one-out split, negative sampling, and recommendation candidate filtering.
- [x] Add NCF model and ranking metrics.
- [x] Add training/evaluation/recommendation CLI.
- [x] Add unit tests and project README.
- [x] Pin WSL2 GTX 1070 Ti compatible PyTorch CUDA dependencies with `uv add`.

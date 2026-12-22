# nuuops-perception

Python project for LiDAR perception in NuuOps. This repository contains the package
structure and development tools. The first milestone is tracking one walking person
while Nuusku stays parked. The Java backend owns robot communication and motion.

## Development

Use Python 3.13 and uv. From the repository root, run:

```sh
uv sync --locked
uv run pre-commit install
```

## Checks

```sh
uv run ruff format --check
uv run ruff check
uv run mypy
uv run lint-imports
uv run python tools/check_structure.py src/nuuops_perception
uv run pytest
uv build
```

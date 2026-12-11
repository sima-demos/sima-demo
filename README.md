# sima-demo

A uv-installable Python library that runs the SiMa demos on a DevKit: `setup`, `up`, `down`,
`status` and `logs`. Each demo's `demo.py` pins it in its PEP 723 header.

Work in progress; not released yet.

## Development

```
uv sync
uv run ruff check
uv run ruff format --check
uv run pytest
```

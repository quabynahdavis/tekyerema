# uv Package Manager Guide

## Why uv?

[uv](https://github.com/astral-sh/uv) is an extremely fast Python package installer and resolver written in Rust. It replaces `pip`, `pip-tools`, `pipx`, `poetry`, `virtualenv`, and `twine` with a single binary.

## Core Commands

| Command | Purpose |
|---------|---------|
| `uv sync` | Install project dependencies (creates `.venv`) |
| `uv run <cmd>` | Run command in project environment |
| `uv add <pkg>` | Add dependency to `pyproject.toml` |
| `uv remove <pkg>` | Remove dependency from `pyproject.toml` |
| `uv lock` | Update `uv.lock` without installing |
| `uv pip list` | List installed packages |
| `uv pip show <pkg>` | Show package details |

## Project Workflow

### Adding a Dependency

```bash
# Add runtime dependency
uv add requests

# Add development dependency (optional group)
uv add --dev pytest

# Add with version constraint
uv add "numpy>=2.0.0,<3.0.0"
```

### Updating Dependencies

```bash
# Update all to latest compatible versions
uv sync --upgrade

# Update specific package
uv add numpy@latest
```

### Locking

`uv.lock` is committed to version control for reproducible builds:
```bash
uv lock  # Regenerate lock file
git add uv.lock
```

## Virtual Environment

- uv automatically manages `.venv` in project root
- No manual activation needed - use `uv run <command>`
- Manual activation if needed: `source .venv/bin/activate`

## Build Backend

Project uses `uv_build` as the build backend (see `pyproject.toml`):

```toml
[build-system]
requires = ["uv_build>=0.13.14,<0.14.0"]
build-backend = "uv_build"
```

## CI Integration

```yaml
# Example GitHub Actions
- uses: astral-sh/setup-uv@v3
- run: uv sync --frozen
- run: uv run pytest
```

## Common Issues

### `VIRTUAL_ENV=activate` Warning

```
warning: `VIRTUAL_ENV=activate` does not match the project environment path `.venv`
```

This occurs when a stale `activate/` directory exists. Remove it:
```bash
rm -rf activate/
```

Then re-run `uv sync`.

### Python Version

Project requires Python >= 3.12 (`.python-version`):
```bash
# uv will auto-install correct Python if available
uv python install 3.12
```

### Cache Location

uv caches packages in:
- Linux: `~/.cache/uv`
- macOS: `~/Library/Caches/uv`
- Windows: `%LOCALAPPDATA%\uv\cache`

Clear cache: `uv cache clean`
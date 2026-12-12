"""Cross-platform virtual-environment bootstrap and dependency sanity check."""

from __future__ import annotations

import argparse
import importlib.util
import subprocess
import sys
import venv
from pathlib import Path

REQUIRED_MODULES = ("numpy", "pydantic", "pydantic_settings", "yaml", "typer", "rich")
DEV_MODULES = ("pytest", "pytest_asyncio", "pytest_cov", "mypy", "ruff", "hypothesis")


def check_environment(root: Path, include_dev: bool = True) -> int:
    """Validate Python and required imports without changing the environment."""
    if sys.version_info < (3, 11):
        print("Python 3.11 or newer is required.", file=sys.stderr)
        return 1
    if not (root / "pyproject.toml").is_file():
        print(f"Missing project metadata at {root / 'pyproject.toml'}", file=sys.stderr)
        return 1
    modules = REQUIRED_MODULES + (DEV_MODULES if include_dev else ())
    missing = [name for name in modules if importlib.util.find_spec(name) is None]
    if missing:
        print("Missing Python modules: " + ", ".join(missing), file=sys.stderr)
        print('Install with: python -m pip install -e ".[dev,viz]"', file=sys.stderr)
        return 1
    print(f"Environment OK: Python {sys.version.split()[0]} ({sys.platform})")
    return 0


def _venv_python(venv_dir: Path) -> Path:
    """Return the platform-specific interpreter path inside a virtual environment."""
    return venv_dir / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="check the environment without installing")
    parser.add_argument("--runtime-only", action="store_true", help="omit development-tool checks")
    parser.add_argument("--venv", type=Path, default=Path(".venv"), help="project virtual environment path")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    venv_dir = args.venv if args.venv.is_absolute() else root / args.venv
    venv_python = _venv_python(venv_dir)

    if args.check:
        if sys.prefix == sys.base_prefix and venv_python.is_file():
            command = [str(venv_python), str(Path(__file__).resolve()), "--check"]
            if args.runtime_only:
                command.append("--runtime-only")
            return subprocess.run(command, cwd=root, check=False).returncode
        return check_environment(root, include_dev=not args.runtime_only)

    interpreter = Path(sys.executable)
    if sys.prefix == sys.base_prefix:
        if not venv_python.exists():
            print(f"Creating project virtual environment at {venv_dir}")
            venv.EnvBuilder(with_pip=True, clear=False).create(venv_dir)
        interpreter = venv_python
    command = [str(interpreter), "-m", "pip", "install", "-e", ".[dev,viz]"]
    print("Bootstrapping project environment:", " ".join(command))
    subprocess.run(command, cwd=root, check=True)
    if interpreter.resolve() != Path(sys.executable).resolve():
        check_command = [str(interpreter), str(Path(__file__).resolve()), "--check"]
        return subprocess.run(check_command, cwd=root, check=False).returncode
    return check_environment(root)


if __name__ == "__main__":
    raise SystemExit(main())

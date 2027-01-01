"""Offline standalone security regression qualification."""

import argparse
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=lambda p: Path(p).resolve(),
        required=True,
    )
    args = parser.parse_args()

    if os.getenv("APP_ENV", "").lower() == "production":
        raise RuntimeError(
            "Research tests forbidden in production"
        )

    args.output.mkdir(parents=True, exist_ok=False)

    directory = args.output / "resolv-edge-pytest"
    directory.mkdir()

    database = directory / "tests.sqlite"

    env = os.environ.copy()

    env.update(
        DATABASE_URL=f"sqlite:///{database}",
        EDGE_RESEARCH_DB=str(database),
        TOOLS_MODE="mock",
        LIVE_REFUNDS_ENABLED="0",
        APP_ENV="development",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
        PYTHONDONTWRITEBYTECODE="1",
    )

    with (args.output / "pytest.log").open("x") as log:

        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                "tests/edgebench",
                "-p",
                "no:cacheprovider",
                f"--junitxml={args.output / 'junit.xml'}",
            ],
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        )

    print(
        f"pytest_exit_code={result.returncode}; "
        f"log={args.output / 'pytest.log'}"
    )

    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())

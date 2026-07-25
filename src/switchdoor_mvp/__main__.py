"""Allow ``python -m switchdoor_mvp`` to invoke the audited CLI."""

from .cli import main


if __name__ == "__main__":
    raise SystemExit(main())

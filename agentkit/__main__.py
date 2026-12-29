"""Allow ``python -m agentkit``."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())

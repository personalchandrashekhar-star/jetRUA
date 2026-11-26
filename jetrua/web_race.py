"""jetRUA Web Race launcher re-exporting reflex.web_race."""
from __future__ import annotations

from reflex.web_race import RaceAborted, RaceArena, create_app, main, run_server

__all__ = ["RaceAborted", "RaceArena", "create_app", "main", "run_server"]

if __name__ == "__main__":
    raise SystemExit(main())

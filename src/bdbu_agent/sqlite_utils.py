"""SQLite connection helpers with deterministic commit, rollback and close.

``sqlite3.Connection`` is a transaction context manager, but its ``__exit__``
does not close the file handle.  That is easy to miss and leaves databases
locked on Windows until the local variable is garbage-collected.  All durable
stores should use this helper for short-lived connections.
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Iterator


_DEFAULT_ISOLATION = object()


@contextmanager
def sqlite_connection(
    database: str | Path,
    *,
    timeout: float = 20,
    isolation_level: str | None | object = _DEFAULT_ISOLATION,
    row_factory: Callable | None = None,
    pragmas: tuple[str, ...] = (),
) -> Iterator[sqlite3.Connection]:
    """Open one short-lived connection and always release its OS handle."""

    kwargs: dict[str, object] = {"timeout": timeout}
    if isolation_level is not _DEFAULT_ISOLATION:
        kwargs["isolation_level"] = isolation_level
    connection = sqlite3.connect(database, **kwargs)
    try:
        if row_factory is not None:
            connection.row_factory = row_factory
        for statement in pragmas:
            connection.execute(statement)
        yield connection
        connection.commit()
    except BaseException:
        connection.rollback()
        raise
    finally:
        connection.close()

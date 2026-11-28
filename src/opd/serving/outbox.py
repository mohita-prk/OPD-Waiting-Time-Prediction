"""A tiny transactional outbox for the prediction log.

Serving beats logging: when the database is unreachable the answer still goes out, and the log record is appended
to a local file instead of being lost. When the database is back the records are replayed. Replay uses
insert-ignore on ``request_id`` and the file is only shortened after rows were stored, so a crash in the middle
can duplicate a replay but never lose a record (consumers tolerate duplicates, which is the standard outbox
contract: https://microservices.io/patterns/data/transactional-outbox.html).

One file per process. In Kubernetes give each pod its own writable volume (an emptyDir mounted at the outbox path);
the records of a pod that is deleted before the database returns are lost, which is the stated limit of this design.
"""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Callable
from pathlib import Path

log = logging.getLogger("opd-pulse-api")


class Outbox:
    def __init__(self, path: Path):
        self.path = Path(path)
        self._lock = threading.Lock()

    def append(self, record: dict) -> None:
        line = json.dumps(record, default=str, sort_keys=True)
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")

    def pending(self) -> int:
        """Number of records waiting (cheap enough to call on every request: one ``stat`` when empty)."""
        try:
            if self.path.stat().st_size == 0:
                return 0
        except FileNotFoundError:
            return 0
        with self._lock:
            return sum(1 for line in self.path.read_text(encoding="utf-8").splitlines() if line.strip())

    def replay(self, store_one: Callable[[dict], None]) -> int:
        """Send every pending record through ``store_one``; stop at the first failure and keep the rest.

        Returns how many records were stored. The file is rewritten with the unsent records only after the
        sending loop ends, so an interrupted replay repeats at most the records already stored (idempotent).
        """
        with self._lock:
            try:
                lines = [line for line in self.path.read_text(encoding="utf-8").splitlines() if line.strip()]
            except FileNotFoundError:
                return 0
            sent = 0
            for line in lines:
                try:
                    store_one(json.loads(line))
                except Exception as error:  # noqa: BLE001 - keep this record and everything after it
                    log.warning("outbox replay stopped after %d of %d records: %s", sent, len(lines), error)
                    break
                sent += 1
            remaining = lines[sent:]
            if remaining:
                self.path.write_text("\n".join(remaining) + "\n", encoding="utf-8")
            else:
                self.path.write_text("", encoding="utf-8")
            return sent

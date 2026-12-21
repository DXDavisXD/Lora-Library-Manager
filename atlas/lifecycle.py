"""Close Atlas (and the Forge it started) when its browser tabs are gone.

Every open Atlas page holds one EventSource connection, so the broker's
subscriber count *is* the number of open tabs. Two signals end a session:

* A page that is closed or navigated away sends ``POST /api/bye`` from
  ``pagehide``. Once no page is left, Atlas waits a short grace period — long
  enough for a reload to reconnect — and exits if none came back.
* A connection that simply drops (the machine slept, the browser crashed, or
  the browser unloaded an idle tab to save memory) sends no goodbye. Exiting
  quickly there would pull Atlas out from under a tab the user still has, so
  the wait is much longer.

The server only learns that a socket is dead when a write to it fails, which
can trail the goodbye by several seconds. So a goodbye is kept until a page
*reconnects* (a reload: the count rises) or, if pages stay open, until it is
clearly stale.

Atlas never exits before any page has connected (started with --no-browser
and not opened yet), nor while a job or a generation is still running.
"""

from __future__ import annotations

import time
from typing import Callable

AFTER_GOODBYE = 10.0          # seconds with no page, after a goodbye: covers a reload
AFTER_SILENT_DROP = 600.0     # seconds with no page, no goodbye: sleep, crash, discarded tab
GOODBYE_STALE = 60.0          # a goodbye while pages stay open is forgotten after this


class BrowserWatch:
    def __init__(self, after_goodbye: float = AFTER_GOODBYE,
                 after_drop: float = AFTER_SILENT_DROP,
                 goodbye_stale: float = GOODBYE_STALE,
                 clock: Callable[[], float] = time.monotonic):
        self.after_goodbye = after_goodbye
        self.after_drop = after_drop
        self.goodbye_stale = goodbye_stale
        self.clock = clock
        self.seen_a_page = False
        self.empty_since: float | None = None
        self.goodbye_at: float | None = None
        self.last_count = 0

    def goodbye(self) -> None:
        """A page said it is going away."""
        self.goodbye_at = self.clock()

    def should_exit(self, open_pages: int, busy: bool) -> bool:
        now = self.clock()
        if self.goodbye_at is not None:
            if open_pages > self.last_count:
                self.goodbye_at = None            # a page (re)connected: it was a reload
            elif open_pages > 0 and now - self.goodbye_at > self.goodbye_stale:
                self.goodbye_at = None            # one tab of several closed, long ago
        self.last_count = open_pages

        if open_pages > 0:
            self.seen_a_page = True
            self.empty_since = None
            return False
        if not self.seen_a_page:
            return False
        if self.empty_since is None:
            self.empty_since = now
        if busy:
            return False
        wait = self.after_goodbye if self.goodbye_at is not None else self.after_drop
        return now - self.empty_since >= wait


WATCH = BrowserWatch()

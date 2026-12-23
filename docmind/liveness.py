"""Notice when a service this process depends on stops answering.

A frozen service still accepts connections, so a request to it only waits, and no
error ever arrives. While the API runs, it therefore keeps asking each service for a
sign of life. When one stays silent, everything that waits for it leaves at once, and
new work is refused until it answers again.
"""
import asyncio
import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

logger = logging.getLogger(__name__)

# Together, two seconds are the longest that a question waits for a service that froze.
CHECK_EVERY_SECONDS = 0.5
SILENT_AFTER_SECONDS = 1.5


class ServiceLost(RuntimeError):
    """The service did not answer. Work that already reached it may still finish there."""


class ServiceClosed(RuntimeError):
    """Raised by a check when the service refuses new connections. If it was killed, the work
    that waits for it has failed already. If it is stopping in good order, that work still finishes.
    Windows takes two seconds to report a refusal, so there a stopping service counts as silent."""


class Service:
    """One service. Outside the API nothing watches it, so it never counts as lost."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.lost = False
        self._waiting: set[asyncio.Timeout] = set()

    def report(self, answers: bool, release: bool = True) -> None:
        if self.lost == answers:
            logger.warning("%s %s", self.name, "answers again" if answers else "stopped answering")
        self.lost = not answers
        if self.lost and release:
            for limit in self._waiting:
                limit.reschedule(asyncio.get_running_loop().time())
            self._waiting.clear()

    @asynccontextmanager
    async def needed(self) -> AsyncIterator[None]:
        """Wait for this service inside the block. Raises ServiceLost as soon as it is lost."""
        if self.lost:
            raise ServiceLost(f"{self.name} is not answering")
        try:
            async with asyncio.timeout(None) as limit:
                self._waiting.add(limit)
                try:
                    yield
                finally:
                    self._waiting.discard(limit)
        except TimeoutError as exc:
            if limit.expired():
                raise ServiceLost(f"{self.name} stopped answering") from exc
            raise

    async def watch(self, check: Callable[[], Awaitable[object]]) -> None:
        """Repeat the check until cancelled. A check that hangs is left waiting, because
        a frozen service answers that same check as soon as it runs again."""
        while True:
            answer = asyncio.ensure_future(check())
            try:
                done, _ = await asyncio.wait({answer}, timeout=SILENT_AFTER_SECONDS)
                if not done:
                    self.report(answers=False)
                    await asyncio.wait({answer})
                failure = answer.exception()
                self.report(answers=failure is None, release=not isinstance(failure, ServiceClosed))
            finally:
                answer.cancel()  # Does nothing to a finished check.
            await asyncio.sleep(CHECK_EVERY_SECONDS)


DATABASE = Service("PostgreSQL")

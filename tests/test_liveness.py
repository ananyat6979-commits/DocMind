"""A service that stops answering must not hold the work that waits for it."""
import asyncio
import time

import pytest

from docmind import liveness
from docmind.liveness import DATABASE, Service, ServiceLost
from docmind.llm.execution import cpu_work


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    monkeypatch.setattr(liveness, "CHECK_EVERY_SECONDS", 0.005)
    monkeypatch.setattr(liveness, "SILENT_AFTER_SECONDS", 0.02)


async def until(condition):
    async with asyncio.timeout(5):
        while not condition():
            await asyncio.sleep(0.005)


def test_a_frozen_service_releases_waiting_work_and_refuses_more_until_it_answers():
    async def scenario():
        service, running = Service("test"), asyncio.Event()
        running.set()
        watch = asyncio.create_task(service.watch(running.wait))

        async def work():
            async with service.needed():
                await asyncio.sleep(30)
        waiting = asyncio.create_task(work())
        await asyncio.sleep(0.05)
        assert not service.lost and not waiting.done()

        running.clear()
        started = time.monotonic()
        with pytest.raises(ServiceLost):
            await waiting
        assert time.monotonic() - started < 5
        with pytest.raises(ServiceLost):
            await work()

        running.set()
        await until(lambda: not service.lost)
        async with service.needed():
            pass
        watch.cancel()
    asyncio.run(scenario())


def test_a_refused_check_also_loses_the_service_and_the_next_one_finds_it_again():
    async def scenario():
        service, up = Service("test"), False

        async def check():
            if not up:
                raise ConnectionRefusedError
        watch = asyncio.create_task(service.watch(check))
        await until(lambda: service.lost)
        up = True
        await until(lambda: not service.lost)
        watch.cancel()
    asyncio.run(scenario())


def test_a_deadline_inside_the_block_stays_a_deadline():
    async def scenario():
        async with asyncio.timeout(0.01), Service("test").needed():
            await asyncio.sleep(30)
    with pytest.raises(TimeoutError):
        asyncio.run(scenario())


def test_database_work_ends_when_the_database_is_lost(monkeypatch):
    monkeypatch.setattr(DATABASE, "lost", False)

    async def scenario():
        asyncio.get_running_loop().call_later(0.05, DATABASE.report, False)
        # Two steps are stuck in the database, and a third waits for its turn.
        return await asyncio.gather(*(cpu_work(time.sleep, 0.5) for _ in range(3)), return_exceptions=True)
    started = time.monotonic()
    results = asyncio.run(scenario())
    assert [type(result) for result in results] == [ServiceLost] * 3
    assert time.monotonic() - started < 5


def test_the_api_keeps_idle_connections_longer_than_a_load_balancer(monkeypatch):
    import uvicorn

    from docmind.api import server

    started = []
    monkeypatch.setattr(uvicorn, "run", lambda app, **options: started.append(uvicorn.Config(app, **options)))
    monkeypatch.setattr("sys.argv", ["server"])
    server.main()
    assert started[0].timeout_keep_alive > 60


def test_the_server_loads_its_models_before_it_takes_questions(monkeypatch):
    from docmind import embeddings
    from docmind.api import main, server

    assert embeddings._model is None
    assert server.ready_app() is main.app
    assert embeddings._model is not None

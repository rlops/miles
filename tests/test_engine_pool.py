"""EnginePool: engine states, shrink ordering and draining."""

from unittest import mock

import pytest

from miles.ray import engine_pool
from miles.ray.engine_pool import EnginePool


class _Remote:
    def __init__(self, engine, name):
        self._engine, self._name = engine, name

    def remote(self, **kwargs):
        return self._engine.handle_call(self._name, kwargs)


class FakeEngine:
    """Stands in for an SGLangEngine actor and records its calls."""

    def __init__(
        self, *, late_requests: int = 0, on_the_way: int = 0, never_idle: bool = False, fail: tuple[str, ...] = ()
    ):
        self.calls: list[str] = []
        self.late_requests = late_requests
        self.on_the_way = on_the_way
        self.never_idle = never_idle
        self.fail = set(fail)
        self.running = 1

    def __getattr__(self, name):
        return _Remote(self, name)

    def handle_call(self, name, kwargs):
        self.calls.append(name)
        if name in self.fail:
            raise RuntimeError(f"injected {name} failure")
        if name == "abort_all_requests":
            self.running = 0
            if self.late_requests:
                self.late_requests -= 1
                self.running = 1
        if name == "unregister_from_router":
            return self.on_the_way + self.running
        if name == "is_idle":
            idle = self.running == 0 and not self.never_idle
            if self.on_the_way:  # arrives right after the engine reported idle
                self.on_the_way -= 1
                self.running = 1
            return idle
        return None


@pytest.fixture(autouse=True)
def _no_ray(monkeypatch):
    monkeypatch.setattr(engine_pool.ray, "get", lambda refs, timeout=None: refs)
    monkeypatch.setattr(engine_pool, "_DRAIN_POLL_S", 0.0)


def test_shrink_closes_routing_and_drains_before_releasing_memory():
    engines = [FakeEngine(), FakeEngine()]
    pool = EnginePool(engines)

    assert pool.shrink_engines([0]) == [0]

    assert engines[0].calls == [
        "unregister_from_router",
        "abort_all_requests",
        "unregister_from_router",
        "is_idle",
        "pause_generation",
        "release_memory_occupation",
    ]
    assert engines[1].calls == []
    assert pool.get_engine_states([0, 1]) == {0: "offloaded", 1: "active"}


def test_shrink_aborts_requests_that_arrive_after_the_first_abort():
    engine = FakeEngine(late_requests=1)
    EnginePool([engine]).shrink_engines([0])
    assert engine.calls.count("abort_all_requests") == 2
    assert engine.calls[-1] == "release_memory_occupation"


def test_shrink_waits_for_requests_that_have_not_reached_the_engine_yet():
    """The engine looks idle, but the router has already sent it a request."""
    engine = FakeEngine(on_the_way=1)
    engine.running = 0
    EnginePool([engine]).shrink_engines([0])
    assert (engine.on_the_way, engine.running) == (0, 0)
    assert engine.calls.index("release_memory_occupation") > max(
        i for i, name in enumerate(engine.calls) if name == "abort_all_requests"
    )
    assert engine.calls.count("abort_all_requests") == 2


def test_drain_timeout_keeps_the_memory_and_shrink_can_be_repeated(monkeypatch):
    monkeypatch.setattr(engine_pool, "_DRAIN_TIMEOUT_S", 0.0)
    engine = FakeEngine(never_idle=True)
    pool = EnginePool([engine])

    with pytest.raises(RuntimeError, match="still busy: \\[0\\]"):
        pool.shrink_engines([0])
    assert "release_memory_occupation" not in engine.calls
    assert pool.get_engine_states([0]) == {0: "disabling"}

    engine.never_idle = False
    assert pool.shrink_engines([0]) == [0]


def test_shrink_waits_for_an_engine_that_is_too_busy_to_answer(monkeypatch):
    """The real idle check times out twice before the engine answers."""
    sglang_engine = pytest.importorskip("miles.backends.sglang_utils.sglang_engine")
    requests = sglang_engine.requests
    idle = mock.Mock(**{"json.return_value": {"aggregate": {"total_reqs": 0}}})
    get = mock.Mock(side_effect=[requests.ReadTimeout(), requests.ReadTimeout(), idle])
    monkeypatch.setattr(requests, "get", get)

    class BusyEngine(FakeEngine):
        node_rank, server_host, server_port = 0, "127.0.0.1", 1

        def handle_call(self, name, kwargs):
            result = super().handle_call(name, kwargs)
            return sglang_engine.SGLangEngine.is_idle(self) if name == "is_idle" else result

    engine = BusyEngine()
    pool = EnginePool([engine])
    assert pool.shrink_engines([0]) == [0]
    assert get.call_count == 3
    assert engine.calls[-1] == "release_memory_occupation"
    assert pool.get_engine_states([0]) == {0: "offloaded"}


def test_shrink_does_not_release_memory_while_the_router_may_still_dispatch():
    engine = FakeEngine(fail=("unregister_from_router",))
    with pytest.raises(RuntimeError, match="unregister_from_router"):
        EnginePool([engine]).shrink_engines([0])
    assert engine.calls == ["unregister_from_router"]


def test_shrink_continues_when_pause_fails():
    pool = EnginePool([FakeEngine(fail=("pause_generation",))])
    assert pool.shrink_engines([0]) == [0]
    assert pool.get_engine_states([0]) == {0: "offloaded"}


def test_full_cycle_from_init_to_active():
    engine = FakeEngine()
    pool = EnginePool([engine], initial_state="loading")
    pool.finish_init_offload([0])
    assert pool.get_engine_states([0]) == {0: "offloaded"}
    pool.expand_engines([0])
    pool.set_weight_version(3, [0])
    assert pool.get_engine_states([0]) == {0: "loading"}
    pool.activate_routing([0])
    assert pool.get_engine_states([0]) == {0: "active"}
    assert engine.calls == [
        "release_memory_occupation",
        "resume_memory_occupation",
        "update_weight_version",
        "register_with_router",
    ]


@pytest.mark.parametrize("method", ["expand_engines", "activate_routing", "finish_init_offload"])
def test_transitions_reject_the_wrong_state(method):
    engine = FakeEngine()
    with pytest.raises(RuntimeError, match="is 'active', expected"):
        getattr(EnginePool([engine]), method)([0])
    assert engine.calls == []


def test_missing_engines_are_rejected():
    pool = EnginePool([None])
    with pytest.raises(RuntimeError, match="no live actor"):
        pool.get_engine_handles([0])
    with pytest.raises(KeyError, match="unknown engine_index"):
        pool.get_engine_states([5])


def test_shutdown_reaches_every_engine_even_if_one_fails(monkeypatch):
    killed = []
    monkeypatch.setattr(engine_pool.ray, "kill", lambda handle, no_restart: killed.append(handle))
    engines = [FakeEngine(fail=("shutdown",)), None, FakeEngine()]
    pool = EnginePool(engines)
    pool.shutdown_hard()
    assert killed == [engines[0], engines[2]]
    assert pool.get_engine_states([0, 1, 2]) == {0: "shell", 1: "shell", 2: "shell"}


# -- weight sync under load (rlix#42) ------------------------------------


def test_an_engine_that_never_answers_does_not_block_the_pool(monkeypatch):
    def _get(refs, timeout=None):
        assert timeout is not None, "waits forever for an engine that is stuck"
        raise engine_pool.ray.exceptions.GetTimeoutError("not ready")

    pool = EnginePool([FakeEngine(), FakeEngine()])
    monkeypatch.setattr(engine_pool.ray, "get", _get)
    with pytest.raises(RuntimeError, match=r"unregister_from_router did not finish within 60s on engines \[1\]"):
        pool.shrink_engines([1])


def test_quiesce_closes_routing_and_drains_but_keeps_the_engine_active():
    engines = [FakeEngine(late_requests=1), FakeEngine()]
    pool = EnginePool(engines)

    assert pool.quiesce_for_sync([0]) == [0]

    assert engines[0].calls[:2] == ["unregister_from_router", "abort_all_requests"]
    assert engines[0].calls.count("abort_all_requests") == 2
    assert engines[0].running == 0
    assert "release_memory_occupation" not in engines[0].calls
    assert "pause_generation" not in engines[0].calls
    assert engines[1].calls == []
    assert pool.get_engine_states([0, 1]) == {0: "active", 1: "active"}


def test_quiesce_skips_engines_that_are_not_active():
    engines = [FakeEngine(), FakeEngine()]
    pool = EnginePool(engines)
    pool.shrink_engines([0])
    engines[0].calls.clear()

    assert pool.quiesce_for_sync([0, 1]) == [1]
    assert engines[0].calls == []
    assert pool.quiesce_for_sync([]) == []


def test_quiesce_drain_timeout_names_the_operation(monkeypatch):
    monkeypatch.setattr(engine_pool, "_DRAIN_TIMEOUT_S", 0.0)
    pool = EnginePool([FakeEngine(never_idle=True)])
    with pytest.raises(RuntimeError, match="quiesce_for_sync drain timeout.*still busy: \\[0\\]"):
        pool.quiesce_for_sync([0])
    assert pool.get_engine_states([0]) == {0: "active"}


def test_register_router_if_active_only_registers_active_engines():
    engines = [FakeEngine(), FakeEngine(), FakeEngine()]
    pool = EnginePool(engines)
    pool.quiesce_for_sync([0, 1, 2])
    pool.shrink_engines([0])
    for engine in engines:
        engine.calls.clear()

    # Unknown indices are skipped: the caller's view may be older than the pool's.
    assert pool.register_router_if_active([0, 1, 2, 99]) == [1, 2]
    assert engines[0].calls == []
    assert engines[1].calls == engines[2].calls == ["register_with_router"]


def test_register_router_if_active_with_nothing_to_do():
    """RLix calls this with an empty list at startup to check the method exists."""
    assert EnginePool([FakeEngine()]).register_router_if_active([]) == []


def test_register_router_if_active_reports_a_router_failure():
    pool = EnginePool([FakeEngine(fail=("register_with_router",))])
    with pytest.raises(RuntimeError, match="register_with_router"):
        pool.register_router_if_active([0])


def test_shrink_after_a_sync_aborts_again():
    """A sync leaves no state behind that would let a later shrink skip the abort."""
    engine = FakeEngine()
    pool = EnginePool([engine])
    pool.quiesce_for_sync([0])
    pool.register_router_if_active([0])
    engine.running = 1
    engine.calls.clear()

    assert pool.shrink_engines([0]) == [0]
    assert "abort_all_requests" in engine.calls
    assert engine.running == 0

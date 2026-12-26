"""Engine lifecycle for RLix mode: states, shrink, expand and routing.

This is a separate actor from ``RolloutManager`` so the scheduler can resize
engines while a rollout is running. A Ray actor handles one call at a time, and
``RolloutManager.generate`` takes as long as the rollout, so a shrink sent to
the manager would only start once the rollout is over. Rollouts only talk to
the router, never to the engines, so the two actors share no state. Requests
aborted by a shrink are retried by the rollout code.
"""

import dataclasses
import logging
import time
from typing import Any, Iterable, Literal

import ray

from miles.utils.logging_utils import configure_logger

logger = logging.getLogger(__name__)

# - "shell":     slot without an engine actor.
# - "loading":   engine is awake but not routed yet, weights may be stale.
# - "active":    engine is registered with the router and serves requests.
# - "disabling": routing is closed, requests are being aborted.
# - "offloaded": engine actor is alive, GPU memory is released.
EngineState = Literal["shell", "active", "disabling", "offloaded", "loading"]

_DRAIN_TIMEOUT_S = 30.0
_DRAIN_POLL_S = 0.1
# Longest wait for one call to an engine. It has to end well before RLix gives up
# on the whole resize (180s), so that the pool is free again for the shutdown.
_CALL_TIMEOUT_S = 60.0


@dataclasses.dataclass
class EngineInfo:
    """State of one engine. ``handle`` is ``None`` only in the ``shell`` state."""

    engine_index: int
    state: EngineState
    handle: Any | None = None

    def is_shell(self) -> bool:
        return self.state == "shell"

    def is_alive(self) -> bool:
        return self.state != "shell" and self.handle is not None


class EnginePool:
    """Owns the engine state table. Calls run one at a time, in order."""

    def __init__(self, handles: list, *, initial_state: EngineState = "active"):
        configure_logger()
        self._engines = {
            idx: EngineInfo(idx, "shell" if handle is None else initial_state, handle)
            for idx, handle in enumerate(handles)
        }

    # -- queries ---------------------------------------------------------

    def get_engine_count(self) -> int:
        return len(self._engines)

    def get_engine_states(self, engine_indices: Iterable[int]) -> dict[int, str]:
        return {info.engine_index: info.state for info in self._infos(engine_indices)}

    def get_engine_handles(self, engine_indices: Iterable[int]) -> dict[int, Any]:
        return {info.engine_index: info.handle for info in self._alive(engine_indices)}

    # -- lifecycle -------------------------------------------------------

    def set_weight_version(self, version: int, engine_indices: Iterable[int]) -> int:
        """Publish ``version`` on the engines. Called once at the end of a weight sync."""
        self._call(self._alive(engine_indices), "update_weight_version", weight_version=str(version))
        return int(version)

    def shrink_engines(
        self, engine_indices: Iterable[int], *, post_sleep_vram_threshold_gb: float | None = None
    ) -> list[int]:
        """Stop routing to the engines, abort their requests and release their memory.

        Returns the sorted engine indices. If a step fails the engines stay in
        ``disabling`` and the call can be repeated.
        """
        infos = self._alive(engine_indices)
        indices = [info.engine_index for info in infos]
        if not infos:
            return []
        for info in infos:
            if info.state == "active":
                info.state = "disabling"
        # Routing has to be closed before the memory goes away.
        self._call(infos, "unregister_from_router")
        logger.info(
            "[EnginePool] shrink_engines: disabled router workers prior to release engine_indices=%s", indices
        )
        self._abort_and_drain(infos)
        try:
            # Moves GPU buffers out of the way so the release returns them too.
            self._call(infos, "pause_generation", mode="retract")
        except Exception as exc:  # noqa: BLE001
            # Keep going: the memory check after the release catches a leak.
            logger.warning("shrink_engines: pause_generation failed (engine_indices=%s): %r", indices, exc)
        self._call(infos, "release_memory_occupation", tags=None)
        if post_sleep_vram_threshold_gb is not None:
            resident_gb = self._call(
                infos, "log_post_sleep_residual_diagnostics", threshold_gb=post_sleep_vram_threshold_gb
            )
            logger.info(
                "shrink_engines: post-sleep SGLang residual diagnostics per_engine=%s GiB "
                "engine_indices=%s (whole-GPU hard gate runs in RLix)",
                [None if gb is None else round(float(gb), 3) for gb in resident_gb],
                indices,
            )
        self._set_state(infos, "offloaded")
        return indices

    def expand_engines(self, engine_indices: Iterable[int]) -> list[int]:
        """``offloaded -> loading``: wake the engines without routing to them yet.

        The caller syncs weights next and then calls :meth:`activate_routing`.
        """
        infos = self._in_state(engine_indices, "offloaded")
        self._call(infos, "resume_memory_occupation", tags=None)
        return self._set_state(infos, "loading")

    def activate_routing(self, engine_indices: Iterable[int]) -> list[int]:
        """``loading -> active``: let the router send requests to the engines."""
        infos = self._in_state(engine_indices, "loading")
        self._call(infos, "register_with_router")
        indices = self._set_state(infos, "active")
        logger.info("[EnginePool] activate_routing: registered router workers engine_indices=%s", indices)
        return indices

    def quiesce_for_sync(self, engine_indices: Iterable[int]) -> list[int]:
        """Stop routing to the ``active`` engines and abort their requests before a weight sync.

        The engines stay ``active`` and keep their memory. The caller syncs
        weights next and then calls :meth:`register_router_if_active`. Without
        this, new requests keep the engine queue non-empty and the sync's
        ``/flush_cache`` times out. Engines in any other state are skipped.
        Returns the engine indices that were quiesced.
        """
        infos = [info for info in self._infos(engine_indices) if info.state == "active"]
        if not infos:
            return []
        self._call(infos, "unregister_from_router")
        self._abort_and_drain(infos, op="quiesce_for_sync")
        return [info.engine_index for info in infos]

    def register_router_if_active(self, engine_indices: Iterable[int]) -> list[int]:
        """Route to the engines that are ``active`` right now, after a weight sync.

        The state check and the registration happen in one call, so a shrink
        cannot run between them. Engines in any other state, and unknown
        indices, are skipped. Returns the engine indices that were registered.
        """
        infos = [
            self._engines[idx]
            for idx in sorted({int(idx) for idx in engine_indices})
            if idx in self._engines and self._engines[idx].state == "active"
        ]
        self._call(infos, "register_with_router")
        return [info.engine_index for info in infos]

    def finish_init_offload(self, engine_indices: Iterable[int]) -> list[int]:
        """``loading -> offloaded``: park the engines after init, before they were ever routed."""
        infos = self._in_state(engine_indices, "loading")
        self._call(infos, "release_memory_occupation", tags=None)
        return self._set_state(infos, "offloaded")

    def shutdown_hard(self) -> None:
        """Kill every engine. Best effort: one failure does not stop the others."""
        for info in self._engines.values():
            if info.handle is None:
                continue
            try:
                # Kills the SGLang server processes, which ray.kill would orphan.
                ray.get(info.handle.shutdown.remote(), timeout=10.0)
            except Exception as exc:  # noqa: BLE001
                logger.warning("shutdown_hard: engine %d shutdown failed: %r", info.engine_index, exc)
            try:
                ray.kill(info.handle, no_restart=True)
            except Exception as exc:  # noqa: BLE001
                logger.warning("shutdown_hard: engine %d ray.kill failed: %r", info.engine_index, exc)
            info.handle = None
            info.state = "shell"

    # -- helpers ---------------------------------------------------------

    def _abort_and_drain(self, infos: list[EngineInfo], *, op: str = "shrink_engines") -> None:
        deadline = time.monotonic() + _DRAIN_TIMEOUT_S
        self._call(infos, "abort_all_requests")
        while busy := self._busy(infos):
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    f"{op} drain timeout after {_DRAIN_TIMEOUT_S:.0f}s; "
                    f"still busy: {[info.engine_index for info in busy]}"
                )
            time.sleep(_DRAIN_POLL_S)
            # A request the router sent just before routing closed can arrive
            # after the first abort and would otherwise run to completion.
            self._call(busy, "abort_all_requests")

    def _busy(self, infos: list[EngineInfo]) -> list[EngineInfo]:
        """Engines that have requests, or that a request is still on its way to.

        The router is asked first: routing is closed, so once it has nothing in
        flight nothing new can reach the engine.
        """
        in_flight = self._call(infos, "unregister_from_router")
        idle = self._call(infos, "is_idle")
        return [info for info, count, is_idle in zip(infos, in_flight, idle, strict=True) if count or not is_idle]

    def _infos(self, engine_indices: Iterable[int]) -> list[EngineInfo]:
        indices = sorted({int(idx) for idx in engine_indices})
        unknown = [idx for idx in indices if idx not in self._engines]
        if unknown:
            raise KeyError(f"unknown engine_index {unknown}; known: {sorted(self._engines)}")
        return [self._engines[idx] for idx in indices]

    def _alive(self, engine_indices: Iterable[int]) -> list[EngineInfo]:
        infos = self._infos(engine_indices)
        for info in infos:
            if not info.is_alive():
                raise RuntimeError(f"engine_index {info.engine_index} is {info.state!r} and has no live actor")
        return infos

    def _in_state(self, engine_indices: Iterable[int], state: EngineState) -> list[EngineInfo]:
        infos = self._infos(engine_indices)
        for info in infos:
            if info.state != state:
                raise RuntimeError(f"engine_index {info.engine_index} is {info.state!r}, expected {state!r}")
        return infos

    @staticmethod
    def _set_state(infos: list[EngineInfo], state: EngineState) -> list[int]:
        for info in infos:
            info.state = state
        return [info.engine_index for info in infos]

    @staticmethod
    def _call(infos: list[EngineInfo], method: str, **kwargs) -> list:
        """Run ``method`` on every engine in parallel and wait for all of them."""
        refs = [getattr(info.handle, method).remote(**kwargs) for info in infos]
        try:
            return ray.get(refs, timeout=_CALL_TIMEOUT_S)
        except ray.exceptions.GetTimeoutError as exc:
            raise RuntimeError(
                f"{method} did not finish within {_CALL_TIMEOUT_S:.0f}s on engines "
                f"{[info.engine_index for info in infos]}"
            ) from exc

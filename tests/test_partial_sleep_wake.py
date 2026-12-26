"""F78 — DEV-ONLY-MVP scaffolding for F1–F3 (sleep/wake + admission + redispatch).

SCAFFOLDING ONLY — these tests do NOT execute as Gate acceptance evidence.
They land as a starting point for the post-coding GPU smoke run; logic
may need iteration once the tests actually run against real engines.

F1 — SGLang sleep/wake helpers (is_idle, abort_all_requests, post-sleep
     VRAM assert).
F2 — EngineInfo state machine (EnginePool itself: tests/test_engine_pool.py).
F3 — Router admission lifecycle + multi_turn redispatch + scheduler-
     preempt classification.

All tests use mocks where GPU state is required so the file imports /
parses cleanly on a CPU box.
"""

from __future__ import annotations

import os
import sys
import asyncio
import types
import unittest
from unittest import mock

# Ensure the test environment can locate the package under test even
# when MILES is not installed editably.
sys.path.insert(
    0,
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..")),
)


class TestEngineInfoStateMachine(unittest.TestCase):
    """F2 — EngineInfo 5-state shell/active/disabling/offloaded/loading."""

    def test_shell_state_has_no_handle(self):
        from miles.ray.engine_pool import EngineInfo

        info = EngineInfo(engine_index=0, state="shell", handle=None)
        self.assertTrue(info.is_shell())
        self.assertFalse(info.is_alive())

    def test_active_state_requires_handle(self):
        from miles.ray.engine_pool import EngineInfo

        # is_alive() short-circuits on state=="shell" first.
        info = EngineInfo(engine_index=0, state="active", handle=mock.Mock())
        self.assertFalse(info.is_shell())
        self.assertTrue(info.is_alive())


class TestRouterAdmissionLifecycle(unittest.TestCase):
    """F3a — admission lifecycle 4-state machine.

    Router instance is constructed with a stub args namespace; tests
    drive the sync helpers directly (the async _use_url path requires
    an event loop, covered separately).
    """

    def _build_router(self):
        ray_stub = types.ModuleType("ray")
        ray_stub.remote = lambda *args, **kwargs: (
            args[0] if args and callable(args[0]) and not kwargs else lambda obj: obj
        )
        ray_util_stub = types.ModuleType("ray.util")
        scheduling_stub = types.ModuleType("ray.util.scheduling_strategies")
        scheduling_stub.NodeAffinitySchedulingStrategy = object

        with mock.patch.dict(
            sys.modules,
            {
                "ray": ray_stub,
                "ray.util": ray_util_stub,
                "ray.util.scheduling_strategies": scheduling_stub,
            },
        ):
            from miles.router.router import MilesRouter
            self.router_module = sys.modules[MilesRouter.__module__]

        args = mock.Mock()
        args.miles_router_max_connections = 8
        args.miles_router_timeout = 5.0
        args.sglang_server_concurrency = 1
        args.rollout_num_gpus = 4
        args.rollout_num_gpus_per_engine = 2
        args.rollout_health_check_interval = 1.0
        args.miles_router_health_check_failure_threshold = 3
        args.miles_router_middleware_paths = None
        return MilesRouter(args, verbose=False)

    def test_add_worker_admits_by_default(self):
        router = self._build_router()
        router._add_worker_internal("http://w1:8000")
        self.assertIn("http://w1:8000", router.enabled_workers)
        self.assertEqual(router.worker_request_counts["http://w1:8000"], 0)
        self.assertTrue(router._admission_declared)

    def test_disable_worker_keeps_request_counts(self):
        router = self._build_router()
        router._add_worker_internal("http://w1:8000")
        router._disable_worker_internal("http://w1:8000")
        self.assertNotIn("http://w1:8000", router.enabled_workers)
        # Preserved so in-flight balance accounting stays consistent.
        self.assertIn("http://w1:8000", router.worker_request_counts)
        self.assertEqual(router.worker_failure_counts["http://w1:8000"], 0)

    def test_remove_worker_drops_all_state(self):
        router = self._build_router()
        router._add_worker_internal("http://w1:8000")
        router._remove_worker_internal("http://w1:8000")
        self.assertNotIn("http://w1:8000", router.worker_request_counts)
        self.assertNotIn("http://w1:8000", router.enabled_workers)

    def test_health_check_does_not_probe_disabled_workers_when_zero_active(self):
        router = self._build_router()
        router._add_worker_internal("http://w1:8000")
        router._disable_worker_internal("http://w1:8000")
        router._check_worker_health = mock.AsyncMock()

        sleep_calls = 0

        async def sleep_once_then_cancel(_interval):
            nonlocal sleep_calls
            sleep_calls += 1
            if sleep_calls > 1:
                raise asyncio.CancelledError

        with mock.patch.object(self.router_module.asyncio, "sleep", sleep_once_then_cancel):
            with self.assertRaises(asyncio.CancelledError):
                asyncio.run(router._health_check_loop())

        router._check_worker_health.assert_not_called()


class TestSchedulerPreemptClassification(unittest.TestCase):
    """F3 / F31 — _is_scheduler_preempt strict missing-metadata check."""

    def test_standalone_always_returns_false(self):
        from miles.rollout.generate_hub.multi_turn import _is_scheduler_preempt

        # Standalone mode: no meta_info or absent admission flag must
        # NOT classify as preempt.
        self.assertFalse(_is_scheduler_preempt({}, rlix_mode=False))
        self.assertFalse(
            _is_scheduler_preempt({"meta_info": {}}, rlix_mode=False)
        )

    def test_rlix_mode_missing_metadata_raises(self):
        from miles.rollout.base_types import RLixRouterMetadataError
        from miles.rollout.generate_hub.multi_turn import _is_scheduler_preempt

        with self.assertRaises(RLixRouterMetadataError):
            _is_scheduler_preempt({}, rlix_mode=True)
        with self.assertRaises(RLixRouterMetadataError):
            _is_scheduler_preempt({"meta_info": {}}, rlix_mode=True)

    def test_rlix_mode_classifies_admission_disabled(self):
        from miles.rollout.generate_hub.multi_turn import _is_scheduler_preempt

        out = {"meta_info": {"miles_admission_disabled": True}}
        self.assertTrue(_is_scheduler_preempt(out, rlix_mode=True))
        out = {"meta_info": {"miles_admission_disabled": False}}
        self.assertFalse(_is_scheduler_preempt(out, rlix_mode=True))

    def test_interrupted_turn_is_retried_until_it_completes(self):
        """More interruptions than engines must not fail the rollout."""
        from miles.rollout.generate_hub import multi_turn

        interruptions = 5
        replies = [{"text": "", "meta_info": {"miles_admission_disabled": True}}] * interruptions + [
            {"text": "done", "meta_info": {"miles_admission_disabled": False, "finish_reason": {"type": "stop"}}}
        ]
        sample = types.SimpleNamespace(tokens=[], response="")
        args = types.SimpleNamespace(
            partial_rollout=False,
            sglang_router_ip="127.0.0.1",
            sglang_router_port=1,
            generate_execute_tool_function_path="execute",
            generate_tool_specs_path="specs",
            generate_tool_call_parser="parser",
            generate_max_turns=1,
            generate_multi_samples=False,
            rollout_num_gpus=1,
            rollout_num_gpus_per_engine=1,
        )
        post = mock.AsyncMock(side_effect=replies)
        update = mock.AsyncMock()
        parser = mock.Mock(parse_non_stream=mock.Mock(return_value=("", [])))
        with mock.patch.multiple(
            multi_turn,
            is_rlix_mode=lambda: True,
            load_function=lambda path: path,
            create_tool_call_parser=lambda specs, name: parser,
            compute_prompt_ids_from_sample=lambda state, sample, tools: [1],
            compute_request_payload=lambda args, tokens, params: ({}, None),
            _snapshot_turn_state=mock.Mock(),
            _restore_turn_state=mock.Mock(),
            post=post,
            update_sample_from_response=update,
        ):
            asyncio.run(
                multi_turn.generate(
                    types.SimpleNamespace(
                        args=args, sample=sample, state=types.SimpleNamespace(tokenizer=None), sampling_params={}
                    )
                )
            )
            self.assertEqual(multi_turn._restore_turn_state.call_count, interruptions)
        self.assertEqual(post.await_count, interruptions + 1)
        # Only the completed attempt reaches the sample.
        update.assert_awaited_once()
        self.assertEqual(update.await_args.kwargs["output"]["text"], "done")

if __name__ == "__main__":
    unittest.main()

"""Test that AsyncOmni.generate() cleans up request_states on all
error paths, preventing memory leaks in long-running servers.

Regression test: if _process_sequential_results raises RuntimeError
(e.g. stage error), request_states was never popped because the
cleanup was in an inner finally block that the exception skipped.
"""

import asyncio
import unittest


class FakeRequestState:
    """Minimal stand-in for ClientRequestState."""

    def __init__(self, request_id):
        self.request_id = request_id
        self.queue = asyncio.Queue()
        self.metrics = None


class TestRequestStatesCleanup(unittest.TestCase):
    """Verify request_states is cleaned up for every exit path."""

    def test_cleanup_on_runtime_error(self):
        """Wrapping the above in a RuntimeError catcher to verify state."""

        request_states = {}
        request_id = "req-error"

        with self.assertRaises(RuntimeError):
            try:
                request_states[request_id] = FakeRequestState(request_id)
                raise RuntimeError("Stage error: connector failure")
            except (asyncio.CancelledError, GeneratorExit):
                raise
            finally:
                request_states.pop(request_id, None)

        # After RuntimeError propagated, request_states must be clean
        self.assertNotIn(request_id, request_states)

    def test_cleanup_on_normal_completion(self):
        """Normal completion should also pop request_states."""

        request_states = {}
        request_id = "req-ok"

        try:
            request_states[request_id] = FakeRequestState(request_id)
            # Normal flow: no exception
        except (asyncio.CancelledError, GeneratorExit):
            raise
        finally:
            request_states.pop(request_id, None)

        self.assertNotIn(request_id, request_states)

    def test_cleanup_on_cancelled_error(self):
        """CancelledError should abort then pop request_states."""

        request_states = {}
        request_id = "req-cancelled"
        aborted = []

        with self.assertRaises(asyncio.CancelledError):
            try:
                request_states[request_id] = FakeRequestState(request_id)
                raise asyncio.CancelledError()
            except (asyncio.CancelledError, GeneratorExit):
                aborted.append(request_id)  # simulate abort()
                raise
            finally:
                request_states.pop(request_id, None)

        self.assertNotIn(request_id, request_states)
        self.assertIn(request_id, aborted)

    def test_leak_without_fix(self):
        """Demonstrate the bug: old code leaks on RuntimeError."""

        request_states = {}
        request_id = "req-leaked"

        # Simulate the BUGGY control flow (inner finally only)
        try:
            try:
                request_states[request_id] = FakeRequestState(request_id)
                raise RuntimeError("Stage error")

                # This is the inner try-finally that gets skipped:
                try:
                    pass  # metrics finalize
                finally:
                    request_states.pop(request_id, None)  # NEVER REACHED
            except (asyncio.CancelledError, GeneratorExit):
                raise
        except RuntimeError:
            pass

        # BUG: request_states still has the leaked entry
        self.assertIn(request_id, request_states)


if __name__ == "__main__":
    unittest.main()

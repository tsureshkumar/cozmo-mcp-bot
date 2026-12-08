"""Cozmo-MCP: Autonomous AI creature and MCP server for Anki Cozmo."""

from __future__ import annotations

import time


_PYCOZMO_PATCHED = False


def apply_pycozmo_transport_fixes() -> None:
    """Fix pycozmo SendThread ACK-timeout starvation and full-window CPU spin."""
    global _PYCOZMO_PATCHED
    if _PYCOZMO_PATCHED:
        return
    try:
        from pycozmo.conn import SendThread
    except Exception:
        return

    def _patched_ack(self, seq: int, last_ack: int) -> None:
        now = time.perf_counter()
        with self.lock:
            prev_expected = self.window.expected_seq
            self.window.acknowledge(seq)
            self.last_ack = last_ack
            # Only reset ACK timeout when the send window actually advances;
            # duplicate ACKs from RobotState must not starve retransmissions.
            if self.window.expected_seq != prev_expected or self.last_ack_time == 0:
                self.last_ack_time = now

    orig_run = SendThread.run

    def _patched_run(self) -> None:
        while not self.stop_flag:
            try:
                resend_pkts = self._resend_messages()
                new_pkts, last_ack = self._collect_messages()
                pkts = resend_pkts + new_pkts
                if pkts:
                    self._send_packets(pkts, last_ack)
                elif self.disconnected or self.window.is_full():
                    time.sleep(0.005)
            except Exception:
                pass

    del orig_run
    SendThread.ack = _patched_ack  # type: ignore[method-assign]
    SendThread.run = _patched_run  # type: ignore[method-assign]
    _PYCOZMO_PATCHED = True


apply_pycozmo_transport_fixes()

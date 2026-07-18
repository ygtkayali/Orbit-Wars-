import sys


DEBUG_TRACE = True


def reset_trace_state():
    # No persistent trace state since the posture pipeline was removed. Kept
    # because the test harness calls it between games.
    pass


def emit_turn_trace(turn, trace):
    if DEBUG_TRACE and trace:
        print(f"\n=== Turn {turn} ===", file=sys.stderr)
        print("\n".join(trace), file=sys.stderr)

"""Wall-clock limits for local experiment processes and their process groups."""
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import threading
import time


def _save(path, value):
    if path is not None:
        path = Path(path)
        temporary = path.with_name(path.name + '.tmp')
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
        temporary.replace(path)


@contextmanager
def _interruptible():
    previous = {}
    state = {'defer': False, 'pending': False}
    if threading.current_thread() is threading.main_thread():
        def interrupt(signum, frame):
            if state['defer']:
                state['pending'] = True
            else:
                raise KeyboardInterrupt
        for signum in (signal.SIGINT, signal.SIGTERM):
            previous[signum] = signal.signal(signum, interrupt)
    try:
        yield state
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)


def _live_group(pgid):
    result = subprocess.run(['ps', '-axo', 'pid=,pgid=,stat='],
                            capture_output=True, text=True, check=True, timeout=5)
    rows = []
    for line in result.stdout.splitlines():
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 3 or not parts[0].isdigit() or not parts[1].isdigit():
            raise ValueError('unreadable process table; cleanup cannot be verified')
        rows.append((int(parts[0]), int(parts[1]), parts[2]))
    if not any(pid == os.getpid() for pid, _, _ in rows):
        raise ValueError('incomplete process table; cleanup cannot be verified')
    return [pid for pid, group, state in rows if group == pgid and not state.startswith('Z')]


def terminate_group(process, grace=1.):
    """The leader may already have exited while a compiler/solver remains alive."""
    signals = []
    for signum in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(process.pid, signum)
            signals.append(signal.Signals(signum).name)
        except ProcessLookupError:
            pass
        except PermissionError:
            # macOS can reject signaling a group containing only zombies.
            if _live_group(process.pid):
                raise
        if signum == signal.SIGTERM:
            try:
                process.wait(timeout=grace)
            except subprocess.TimeoutExpired:
                pass
    process.wait(timeout=5)
    deadline = time.monotonic() + 1.
    while True:
        alive = _live_group(process.pid)
        if not alive or time.monotonic() >= deadline:
            return {'complete': not alive, 'signals': signals, 'remaining_pids': alive}
        time.sleep(.02)


def bounded_process(command, cwd, stdout, stderr, timeout, *, progress=None,
                    execution_path=None, env=None, grace=1.):
    """Run in a new session; finalize cleanup before publishing completion.

    Native Agent-MFEM compiler, mesher and solver calls inherit this group.
    Codex tool sessions use the separate comparison controller's scope tracker.
    """
    if timeout is not None and (not math.isfinite(timeout) or timeout <= 0):
        raise ValueError('process timeout must be positive and finite, or None')
    started = time.monotonic()
    evidence = {'status': 'starting', 'started_at_utc': datetime.now(timezone.utc).isoformat(),
                'wall_timeout_s': timeout, 'command': list(map(str, command))}
    _save(execution_path, evidence)
    process = None
    timed_out = interrupted = False
    with _interruptible() as interruption:
        try:
            with Path(stdout).open('w') as output, Path(stderr).open('w') as errors:
                # Do not lose a successfully forked PID if a signal arrives
                # before Popen returns. Children retain normal signal handling.
                interruption['defer'] = True
                try:
                    process = subprocess.Popen(command, cwd=cwd, stdout=output, stderr=errors,
                                               env=env, start_new_session=True)
                finally:
                    interruption['defer'] = False
                evidence.update(status='running', pid=process.pid, pgid=process.pid)
                _save(execution_path, evidence)
                if interruption['pending']:
                    raise KeyboardInterrupt
                while True:
                    remaining = timeout - (time.monotonic() - started) if timeout is not None else 30.
                    if remaining <= 0:
                        timed_out = True
                        break
                    try:
                        process.wait(timeout=min(30., remaining))
                        break
                    except subprocess.TimeoutExpired:
                        if timeout is not None and time.monotonic() - started >= timeout:
                            timed_out = True
                            break
                        if progress is not None:
                            progress(time.monotonic() - started)
        except KeyboardInterrupt:
            interrupted = True
            raise
        finally:
            stopped = time.monotonic()
            if timeout is not None and stopped - started > timeout:
                timed_out = True
            # A second signal must not interrupt cleanup and orphan a solver.
            previous = {}
            if threading.current_thread() is threading.main_thread():
                for signum in (signal.SIGINT, signal.SIGTERM):
                    previous[signum] = signal.signal(signum, signal.SIG_IGN)
            try:
                try:
                    cleanup = terminate_group(process, grace) if process is not None else {
                        'complete': True, 'signals': [], 'remaining_pids': []}
                except (OSError, ValueError, subprocess.SubprocessError) as exc:
                    cleanup = {'complete': False, 'signals': [], 'remaining_pids': [],
                               'error': str(exc)}
                evidence.update(returncode=process.returncode if process is not None else None,
                    timed_out=timed_out, interrupted=interrupted,
                    elapsed_seconds=time.monotonic() - started, cleanup=cleanup,
                    process_seconds=stopped - started, cleanup_seconds=time.monotonic() - stopped,
                    cleanup_complete=cleanup['complete'],
                    ended_at_utc=datetime.now(timezone.utc).isoformat(),
                    status='interrupted' if interrupted else 'timeout' if timed_out else
                           'completed' if process is not None and process.returncode == 0 else 'error')
                if not cleanup['complete']:
                    evidence['status'] = 'cleanup_failed'
                _save(execution_path, evidence)
                if not cleanup['complete']:
                    raise RuntimeError(f"experiment process cleanup failed: {cleanup['remaining_pids']}")
            finally:
                for signum, handler in previous.items():
                    signal.signal(signum, handler)
    return evidence

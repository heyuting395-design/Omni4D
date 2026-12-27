"""Run a logged subprocess with bounded lifetime and process-group cleanup."""
import os
import signal
import subprocess


def run_logged(command, log_path, *, timeout, cwd, env, input_text=None):
    with log_path.open("w", encoding="utf-8") as output:
        process = subprocess.Popen(command, cwd=cwd, env=env, stdout=output,
                                   stderr=subprocess.STDOUT, text=True,
                                   stdin=subprocess.PIPE if input_text is not None else subprocess.DEVNULL,
                                   start_new_session=True)
        try:
            process.communicate(input=input_text, timeout=timeout)
            return process.returncode
        except BaseException:
            for sig in (signal.SIGTERM, signal.SIGKILL):
                try:
                    os.killpg(process.pid, sig)
                except ProcessLookupError:
                    break
                try:
                    process.wait(timeout=10)
                    break
                except subprocess.TimeoutExpired:
                    continue
            raise

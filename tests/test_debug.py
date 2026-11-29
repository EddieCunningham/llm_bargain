"""Tests for llm_bargain/debug.py.

Each test runs a small script in a subprocess. The terminal tests attach the script to a
pseudo-terminal, because the hook only opens pdb when stdin, stdout and stderr are all terminals.
"""

import os
import pty
import select
import subprocess
import sys
import textwrap
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# The opening of the debugger prompt. Plain pdb prints "(Pdb)" and pdbpp prints "(Pdb++)".
PDB_PROMPT = "(Pdb"

RAISING_SCRIPT = textwrap.dedent("""
  from llm_bargain import debug

  def inner():
    secret = 41 + 1
    raise ValueError("boom")

  inner()
""")


def write_script(tmp_path: Path, body: str) -> Path:
  script = tmp_path / "script.py"
  script.write_text(body)
  return script


class Terminal:
  """A subprocess whose stdin, stdout and stderr are one pseudo-terminal."""

  def __init__(self, script: Path):
    self.master, slave = pty.openpty()
    self.proc = subprocess.Popen(
      [sys.executable, str(script)], stdin=slave, stdout=slave, stderr=slave,
      cwd=PROJECT_ROOT, env={**os.environ, "PYTHONPATH": str(PROJECT_ROOT)},
    )
    os.close(slave)
    self.output = ""

  def read_until(self, text: str, count: int = 1, timeout: float = 20.0) -> str:
    """Read until text has appeared count times. macOS drops unread output once the child exits."""
    deadline = time.time() + timeout
    while self.output.count(text) < count and time.time() < deadline:
      ready, _, _ = select.select([self.master], [], [], 0.2)
      if ready:
        try:
          self.output += os.read(self.master, 4096).decode(errors="replace")
        except OSError:
          break
    return self.output

  def wait(self, timeout: float = 20.0) -> int:
    """Wait for exit while reading, since a macOS process blocks closing its pty until output drains."""
    deadline = time.time() + timeout
    while self.proc.poll() is None and time.time() < deadline:
      self.read_until("\0", timeout=0.2)
    return self.proc.wait(timeout=1)

  def send(self, line: str):
    os.write(self.master, (line + "\n").encode())

  def close(self):
    if self.proc.poll() is None:
      self.proc.kill()
    self.proc.wait(timeout=10)
    os.close(self.master)


def test_uncaught_exception_at_a_terminal_opens_pdb_in_the_raising_frame(tmp_path):
  term = Terminal(write_script(tmp_path, RAISING_SCRIPT))
  try:
    out = term.read_until(PDB_PROMPT)
    assert "ValueError: boom" in out
    assert PDB_PROMPT in out
    # The session starts in inner(), so its local variable is visible.
    term.send("p secret")
    out = term.read_until(PDB_PROMPT, count=2)
    assert "42" in out.split("p secret", 1)[-1]
    term.send("q")
    assert term.wait() != 0
  finally:
    term.close()


def test_without_a_terminal_the_default_traceback_is_printed_and_no_pdb_starts(tmp_path):
  script = write_script(tmp_path, RAISING_SCRIPT)
  result = subprocess.run(
    [sys.executable, str(script)], capture_output=True, text=True, stdin=subprocess.DEVNULL,
    cwd=PROJECT_ROOT, env={**os.environ, "PYTHONPATH": str(PROJECT_ROOT)}, timeout=30,
  )
  assert result.returncode == 1
  assert "ValueError: boom" in result.stderr
  assert PDB_PROMPT not in result.stdout + result.stderr


def test_keyboard_interrupt_at_a_terminal_exits_without_pdb(tmp_path):
  term = Terminal(write_script(tmp_path, "from llm_bargain import debug\nraise KeyboardInterrupt\n"))
  try:
    out = term.read_until("KeyboardInterrupt")
    assert term.wait() != 0
    assert "KeyboardInterrupt" in out
    assert PDB_PROMPT not in out
  finally:
    term.close()


def test_run_negotiation_installs_the_hook():
  source = (PROJECT_ROOT / "llm_bargain" / "run_negotiation.py").read_text()
  assert "from llm_bargain import debug" in source

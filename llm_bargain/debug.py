"""Opens pdb at the frame that raised any uncaught exception.

Importing this module installs the hook. A script that dies with an uncaught exception prints the
traceback and then starts a post-mortem pdb session in the frame that raised it. The debugger only
starts when stdin, stdout and stderr are all terminals, so batch jobs, pipes and pytest keep the
default behavior. KeyboardInterrupt and pdb's own quit also keep the default behavior, which means
Ctrl-C and q still end the program.

Adapted from https://gist.github.com/rctay/3169104.
"""
import bdb
import pdb
import sys
import traceback


def at_terminal() -> bool:
  return all(stream is not None and stream.isatty() for stream in (sys.stdin, sys.stdout, sys.stderr))


def excepthook(kind, value, tb):
  interpreter_prompt = hasattr(sys, "ps1")
  if interpreter_prompt or not at_terminal() or issubclass(kind, (bdb.BdbQuit, KeyboardInterrupt, SyntaxError)):
    sys.__excepthook__(kind, value, tb)
    return
  traceback.print_exception(kind, value, tb)
  print()
  pdb.post_mortem(tb)


sys.excepthook = excepthook

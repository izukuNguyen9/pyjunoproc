"""Status, diagnostics and warnings go to stderr so that stdout carries only results (output file paths)."""
import sys


def stderr_log(*args, **kwargs):
    kwargs.setdefault("file", sys.stderr)
    print(*args, **kwargs)

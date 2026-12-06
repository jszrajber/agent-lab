# Python Cheat Sheet

- `with` is shorthand for try/finally: cleanup always runs, even on error.
- `finally` runs before the function actually exits (via return or raise).
- `raise` exits the function immediately; the caller catches it with try/except.
- `@contextmanager`: code before `yield` = enter, code after `yield` = exit.

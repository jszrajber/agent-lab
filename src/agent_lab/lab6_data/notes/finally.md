# Python `finally`

- The `finally` block always runs after a `try`, whether the code exits normally, via `return`, or via an exception.
- It runs before the function actually exits, so it is the place for cleanup such as closing files or releasing locks.
- If an exception is raised and not caught, `finally` still runs first, then the exception propagates to the caller.
- `with` is shorthand for try/finally: cleanup runs even on error.
- Caution: a `return` inside `finally` overrides the value from `try` and silently swallows any in-flight exception.

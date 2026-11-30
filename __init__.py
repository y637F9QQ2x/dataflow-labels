"""Binary Ninja entry point for Dataflow Labels.

Binary Ninja imports this folder as a package under a name it chooses, so every
import below is relative.  Outside Binary Ninja (no ``binaryninja`` module)
there is nothing to register and the import is silently skipped; any other
import failure is written to standard error, which Binary Ninja shows in its
log, so a broken installation does not just vanish.
"""

try:
    from .dataflow_labels.plugin import register as _r

    _r()
except ImportError as _error:
    if _error.name != "binaryninja":
        import sys as _sys
        import traceback as _traceback

        _sys.stderr.write(f"[Dataflow Labels] the plugin could not be loaded: {_error}\n{_traceback.format_exc()}")

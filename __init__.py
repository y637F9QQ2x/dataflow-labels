"""Binary Ninja entry point for Dataflow Labels.

Binary Ninja imports this folder as a package under a name it chooses, so every
import below is relative.  Outside Binary Ninja (no ``binaryninja`` module, or
this file imported on its own) there is nothing to register and the import is
skipped; any other import failure is raised, so Binary Ninja reports the plugin
as failed to load instead of loading nothing.
"""

try:
    from .dataflow_labels.plugin import register as _r

    _r()
except ImportError as _exc:
    if __package__ and (_exc.name or "").partition(".")[0] != "binaryninja":
        raise

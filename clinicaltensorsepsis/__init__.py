"""ClinicalTensorSepsis: a harmonized multi-cohort temporal resource for Sepsis-3 research."""

from importlib import import_module

__version__ = "1.0.0"
USER_TOOLS = ("columns", "cohort", "table", "export", "attach", "label", "explain")


def __getattr__(name):
    if name in USER_TOOLS:
        return getattr(import_module(f"clinicaltensorsepsis.user_tools.{name}"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted([*globals(), *USER_TOOLS])

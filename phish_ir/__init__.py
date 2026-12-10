"""phish_ir: a "Have I seen this phishing email before?" retrieval engine."""  # Package docstring shown by help()

from .engine import SeenBeforeEngine  # Expose the main engine class at package level for easy imports

__all__ = ["SeenBeforeEngine"]  # Declare the public API of the package

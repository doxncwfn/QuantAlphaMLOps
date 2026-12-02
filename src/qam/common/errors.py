class ConfigError(ValueError):
    """An experiment file or variant choice is invalid. Raised before any work starts."""


class NotBuiltError(NotImplementedError):
    """A stage of the refactor that is not built yet. The CLI reports it without a traceback."""

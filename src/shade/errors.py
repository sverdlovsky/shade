class ShadeError(Exception):
    """Base application error."""


class ConfigError(ShadeError):
    pass


class StorageError(ShadeError):
    pass


class ToolError(ShadeError):
    """An error that is safe to show to the model as a tool result."""


class LLMError(ShadeError):
    pass

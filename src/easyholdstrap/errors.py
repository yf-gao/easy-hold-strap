"""The one error a user is meant to read."""


class Refused(ValueError):
    """The files cannot be made: one plain sentence saying what is wrong and what to do."""

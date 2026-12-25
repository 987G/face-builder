"""Errors that mean "this picture cannot be used"; the message is the plain reason written to the log."""

EXIT_BAD, EXIT_GONE = 2, 3     # `python -m facescan match` exit codes: a bad picture; the picture is gone


class BadPicture(Exception):
    """The picture cannot give a face (none found, or the face is turned too far)."""


def missing_file_reason(e: FileNotFoundError) -> str:
    """One plain line for a file the match needs that is not there (the model, a table, a game file)."""
    return f'a file the mod needs is missing: {e.filename or e}'

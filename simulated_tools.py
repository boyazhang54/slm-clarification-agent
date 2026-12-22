"""Execute only against a fictional snapshot; never touch real files."""

import posixpath
from copy import deepcopy


def normalized_path(path):
    if not isinstance(path, str) or not path.startswith("/"):
        raise ValueError("expected an absolute POSIX path")
    return posixpath.normpath(path)


def normalize_call(tool, arguments):
    if tool not in {"copy_file", "move_file"}:
        raise ValueError("unknown tool")
    if not isinstance(arguments, dict):
        raise ValueError("arguments must be an object")
    if set(arguments) - {"source", "destination", "overwrite"}:
        raise ValueError("unknown tool argument")
    if not {"source", "destination"} <= set(arguments):
        raise ValueError("missing source or destination")
    overwrite = arguments.get("overwrite", False)
    if type(overwrite) is not bool:
        raise ValueError("overwrite must be a boolean")
    return {
        "tool": tool,
        "arguments": {
            "source": normalized_path(arguments["source"]),
            "destination": normalized_path(arguments["destination"]),
            "overwrite": overwrite,
        },
    }


def simulate(environment, tool, arguments):
    """Return applicability and a new in-memory state for one tool invocation."""
    state = deepcopy(environment)
    try:
        call = normalize_call(tool, arguments)
        source = call["arguments"]["source"]
        destination = call["arguments"]["destination"]
        overwrite = call["arguments"]["overwrite"]
        files = {file["path"]: file for file in state["files"]}
        directories = set(state["directories"])
        if source not in files:
            raise ValueError("source does not exist")
        if source == destination:
            raise ValueError("source equals destination")
        if posixpath.dirname(destination) not in directories:
            raise ValueError("destination directory does not exist")
        if destination in directories:
            raise ValueError("destination must be a file path")
        if destination in files and not overwrite:
            raise ValueError("destination conflict")
        files[destination] = {**files[source], "path": destination}
        if tool == "move_file":
            del files[source]
        state["files"] = list(files.values())
        return {"ok": True, "state": state, "error": None}
    except (KeyError, ValueError, TypeError) as exc:
        return {"ok": False, "state": state, "error": str(exc)}

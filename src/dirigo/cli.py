import os

from dirigo import io


def open_config_path() -> None:
    os.startfile(io.config_path())

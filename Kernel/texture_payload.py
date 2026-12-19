"""Files carried in a bridge generation, never peer-owned absolute paths."""

import os
from pathlib import Path
import shutil
import tempfile

TRANSPORT = "arena-v1"
MAPS = "maps"


def reserved_name(name):
    stem = name.partition(".")[0].rstrip(" ").upper()
    return (stem in {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"}
            or (len(stem) == 4 and stem[:3] in {"COM", "LPT"}
                and stem[-1] in "0123456789¹²³"))


def relative_file(name):
    if not isinstance(name, str) or not name or "\\" in name:
        raise ValueError("invalid texture payload filename")
    parts = name.split("/")
    if any(not part or part in (".", "..") or part[-1:] in (".", " ")
           or reserved_name(part)
           or any(char in '<>:"|?*' or ord(char) < 32 for char in part)
           for part in parts):
        raise ValueError("invalid texture payload filename")
    return Path(*parts)


def inside(root, relative):
    root = Path(root).resolve()
    target = root / relative_file(relative)
    if not target.resolve().is_relative_to(root):
        raise ValueError("texture payload path leaves its directory")
    return target


def stage_file(generation, name):
    path = inside(generation.directory, name)
    if not path.is_file():
        raise RuntimeError("texture payload is missing: " + name)
    return path


def receive_maps(generation, destination):
    record = generation.record
    if record.get("transport") != TRANSPORT:
        raise RuntimeError("reload RuriBridge in Painter before transferring textures")
    relative = {name for texture_set in record["texture_sets"]
                for entry in texture_set["maps"] for name in entry["files"]}
    jobs = [(stage_file(generation, MAPS + "/" + name), inside(destination, name))
            for name in sorted(relative)]
    for source, target in jobs:
        target.parent.mkdir(parents=True, exist_ok=True)
        # The generation is ephemeral. Replace the project copy only once fully written.
        fd, temporary = tempfile.mkstemp(prefix=".ruribridge-", dir=target.parent)
        os.close(fd)
        try:
            shutil.copyfile(source, temporary)
            os.replace(temporary, target)
        finally:
            Path(temporary).unlink(missing_ok=True)

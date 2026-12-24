from pathlib import Path

from dirigo import io

SYSTEM_CONFIG_TEXT = """\
# Dirigo system configuration
# Fill this in for your system.
"""

DIGITIZER_TEXT = """\
# Default digitizer profile
# Fill this in.
"""

FRAME_ACQ_TEXT = """\
bidirectional_scanning = false
line_width = "1.0 mm"
frame_height = "1.0 mm"
pixel_size = "1.0 μm"
pixel_time = "5 μs" # remove for res-galvo scanning
line_duty_cycle = 0.9
frames_per_acquisition = 1
"""


def _write_if_missing(path: Path, text: str) -> bool:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_text(text, encoding="utf-8")
        return True
    else:
        return False


def main() -> int:
    config_path = io.config_path(ensure_exists=False)

    system_config_path = config_path / "system_config.toml"
    frame_acq_path = config_path / "acquisition" / "frame" / "default_spec.toml"
    digitizer_path = config_path / "digitizer" / "default_profile.toml"

    config_path.mkdir(parents=True, exist_ok=True)   

    print()
    print("Dirigo settings folder (tip: open by calling 'dirigo-config-folder' from the command line):")
    print(f"  \x1b]8;;{config_path.as_uri()}\x1b\\{config_path}\x1b]8;;\x1b\\")
    print()
    
    if _write_if_missing(system_config_path, SYSTEM_CONFIG_TEXT):
        print("Initialized blank system_config.toml. Complete before starting Dirigo.")
        print(f"  \x1b]8;;{system_config_path.as_uri()}\x1b\\{system_config_path}\x1b]8;;\x1b\\")
        print()

    if _write_if_missing(digitizer_path, DIGITIZER_TEXT):
        print("Initialized blank digitizer profile. Complete before starting Dirigo.")
        print(f"  \x1b]8;;{digitizer_path.as_uri()}\x1b\\{digitizer_path}\x1b]8;;\x1b\\")
        print()

    if _write_if_missing(frame_acq_path, FRAME_ACQ_TEXT):
        print("Wrote default frame acquisition specification. Check before starting Dirigo")
        print(f"  \x1b]8;;{frame_acq_path.as_uri()}\x1b\\{frame_acq_path}\x1b]8;;\x1b\\")
        print()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
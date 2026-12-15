import csv
import tomllib
from copy import deepcopy
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
import platformdirs as pd

from dirigo.components import units


def config_path(ensure_exists: bool = True) -> Path:
    path = pd.user_config_path("Dirigo")
    if not path.exists() and ensure_exists:
        raise FileNotFoundError(
            f"Dirigo config folder not found: {path}. Run the dirigo-init script first."
        )
    return pd.user_config_path("Dirigo")


def load_toml(file_name: Path | str) -> dict[str, Any]:
    file_name = Path(file_name)
    if not file_name.exists():
        raise FileNotFoundError(f"Can not find TOML file: {file_name}")
    if file_name.suffix != ".toml":
        raise ValueError(f"Requested to load a non-TOML file: {file_name}")
    with open(file_name, mode="rb") as toml_file:
        toml_contents = tomllib.load(toml_file)
    return toml_contents


try: 
    d = load_toml(config_path() / "writing.toml")           # 1st choice: user-specified path
    _data_path = Path(d['data_path'])
except:
    _data_path = pd.user_documents_path() / "Dirigo"        # Backup path
    
def data_path() -> Path:
    return _data_path


def load_scanner_calibration(
    path: Path | None = None,
) -> tuple:
    if path is None:
        path = config_path() / "scanner/calibration.csv"
    
    ampls, freqs, phases = np.loadtxt(
        path,
        delimiter=',',
        unpack=True,
        skiprows=1
    )
    return ampls, freqs, phases


def load_line_distortion_calibration(
        line_width: units.Position | None,
        name: str = "raster"
    ) -> tuple[float, float]:

    file_path = config_path() / "optics" / f"{name}_line_distortion_calibration.csv"
    data = np.loadtxt(file_path, delimiter=',', dtype=np.float64, skiprows=1, ndmin=2)

    if line_width is not None:
        # search for row with matching line_width
        for r, wl in enumerate(data[:,0]):
            if np.isclose(wl, float(line_width), rtol=1e-3):
                row = r
                break
    else:
        row = 0

    coefs = data[row,1:]

    return (coefs[0], coefs[2]) # use only the magnitude and quadratic distortion


def update_distortion_table(
    scanner_ampl: units.Angle,
    c0=None,
    c1=None,
    c2=None,
    path: Path | None = None, 
):
    """
    Update polynomial coefficients for a given scanner amplitude.

    Parameters
    ----------
    scanner_ampl : units.Angle
        Scanner amplitude (matched in radians).
    c0, c1, c2 : float | None
        Polynomial coefficients to update. None leaves value unchanged.
    path : Path
        CSV file path.
    """
    if path is None:
        path = config_path() / "optics/line_distortion_calibration.csv"
    rows = []
    updated = False

    with path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        if fieldnames is None:
            raise ValueError("CSV has no header")

        for row in reader:
            row_rad = float(row["# scanner amplitude (rad)"])

            if abs(row_rad - scanner_ampl) <= 1e-3:
                if c0 is not None:
                    row["c0"] = f"{float(c0):.16e}"
                if c1 is not None:
                    row["c1"] = f"{float(c1):.16e}"
                if c2 is not None:
                    row["c2"] = f"{float(c2):.16e}"
                updated = True

            rows.append(row)

    if not updated:
        raise ValueError(
            f"No entry found for scanner amplitude {scanner_ampl}"
        )

    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def load_stage_scanner_angle(
        path: Path | None = None
    ) -> units.Angle:
    if path is None:
        path = config_path() / "optics/stage_scanner_angle.csv"

    try:
        data = np.loadtxt(path, delimiter=',', dtype=np.float64, skiprows=1)
        return units.Angle(float(data))
    except FileNotFoundError:
        # If not calibrated, then return 0 angle (no error axis error)
        return units.Angle("0 deg")
    

def load_stage_camera_angle(
    path: Path | None = None
) -> units.Angle:
    if path is None:
        path = config_path() / "optics/stage_camera_angle.csv"
    try:
        data = np.loadtxt(path, delimiter=',', dtype=np.float64, skiprows=1)
        return units.Angle(float(data))
    except FileNotFoundError:
        # If not calibrated, then return 0 angle (no error axis error)
        return units.Angle("0 deg")


def load_signal_offset(
    path: Path | None = None
):
    if path is None:
        path = config_path() / "digitizer/signal_offset.csv"
    try:
        return np.loadtxt(path, delimiter=',', dtype=np.float64, skiprows=1, ndmin=1)
    except FileNotFoundError:
        return np.array([0])


def load_line_gradient_calibration(
        line_width: units.Position,
        name: str = "raster"
    ) -> tuple:
    """
    Returns polynomial coefficients describing the intensity gradient across the line.
    """
    file_path = config_path() / "optics" / f"{name}_line_gradient_calibration.csv"

    data = np.loadtxt(file_path, delimiter=',', dtype=np.float64, skiprows=1, ndmin=2)
    candidate_line_widths = data[:,0]

    assert ((data.shape[1] - 1) % 7) == 0
    Nc = (data.shape[1] - 1) // 7

    def extract_coeff(k) -> float | tuple[float, ...]:
        s = 1 + Nc*k
        d = data[i, s:(s+Nc)]
        if d.size == 1:
            return float(d)
        else:
            return tuple(float(e) for e in d)

    for i, candidate in enumerate(candidate_line_widths):
        if np.isclose(candidate, float(line_width), rtol=1e-3):
            c0 = extract_coeff(0)
            c1 = extract_coeff(1)
            c2 = extract_coeff(2)
            c3 = extract_coeff(3)
            c4 = extract_coeff(4)
            c5 = extract_coeff(5)
            c6 = extract_coeff(6)
            return (c0,c1,c2,c3,c4,c5,c6)
    raise RuntimeError("Could not find matching line width calibration")


def load_laser_intensity_calibration(wavelength: units.Position | None = None) -> tuple[float, float]:

    file_path = config_path() / "laser" / "laser_intensity_calibration.csv"
    if not file_path.exists():
        raise FileNotFoundError(f"Could not find calibration file: {file_path}")
    data = np.loadtxt(file_path, delimiter=',', dtype=np.float64, skiprows=1, ndmin=2)

    if wavelength is not None:
        # search for row with matching wavelength
        for r, wl in enumerate(data[:,0]):
            if np.isclose(wl, float(wavelength), rtol=1e-3):
                row = r
                break
    else:
        row = 0

    intensity_min = float(data[row,1])
    intensity_max = float(data[row,2])

    return intensity_min, intensity_max

        
_CONFIG_KEYS = (
    "laser_scanning_optics", "camera_optics", "digitizer", "detectors",
    "objective_z_scanner", "stages", "line_camera", "illuminator", "rotation_stage",
    "frame_grabber", "encoders", "fast_raster_scanner", "slow_raster_scanner",
    "laser", "beam_attenuator", "shutter"
)

class SystemConfig:
    """
    Slotted, read-mostly config: each known section becomes an attribute whose
    value is either a dict[...] or None if the section is absent in TOML.
    No cached_property needed; lookups are direct attribute access.
    """
    __slots__ = (*_CONFIG_KEYS, "_raw")

    # explicit (optional) type hints for IDEs / type checkers
    laser_scanning_optics:  dict[str, Any] | None
    camera_optics:          dict[str, Any] | None
    digitizer:              dict[str, Any] | None
    detectors:              dict[str, Any] | None
    objective_z_scanner:    dict[str, Any] | None
    stages:                 dict[str, Any] | None
    rotation_stage:         dict[str, Any] | None
    line_camera:            dict[str, Any] | None
    illuminator:            dict[str, Any] | None
    laser:                  dict[str, Any] | None
    beam_attenuator:        dict[str, Any] | None
    shutter:                dict[str, Any] | None
    frame_grabber:          dict[str, Any] | None
    encoders:               dict[str, Any] | None
    fast_raster_scanner:    dict[str, Any] | None
    slow_raster_scanner:    dict[str, Any] | None

    def __init__(self, data: dict[str, dict[str, Any]]):
        self._raw = data
        for key in _CONFIG_KEYS:
            setattr(self, key, data.get(key))  # missing -> None

    @classmethod
    def from_toml(cls, toml_path: "Path") -> "SystemConfig":
        return cls(load_toml(toml_path))

    @classmethod
    def from_dict(cls, data: dict) -> "SystemConfig":

        raw: dict[str, dict[str, Any]] = {}

        for key in _CONFIG_KEYS:
            section = data.get(key)

            if section is None:
                continue

            if not isinstance(section, dict):
                raise TypeError(
                    f"SystemConfig section {key!r} must be a dict or None; "
                    f"got {type(section).__name__}"
                )

            raw[key] = dict(section)

        return cls(raw)

    def has(self, key: str) -> bool:
        return getattr(self, key) is not None

    def to_dict(self, *, copy: bool = False, readonly: bool = False) -> dict[str, dict[str, Any] | None]:
        # expose the normalized view (sections -> dict | None)
        d = {k: getattr(self, k) for k in _CONFIG_KEYS}
        if copy:
            return deepcopy(d)
        if readonly:
            return MappingProxyType(d)
        return d

    def raw(self) -> dict[str, dict[str, Any]]:
        # original TOML mapping (no None entries; missing keys absent)
        return self._raw


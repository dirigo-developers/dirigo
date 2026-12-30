import importlib.metadata as im
from functools import cached_property, lru_cache
from typing import TYPE_CHECKING, cast

from dirigo.components.optics import CameraOptics, LaserScanningOptics
from dirigo.hw_interfaces.detector import Detector, DetectorSet

if TYPE_CHECKING:
    from dirigo.components.io import SystemConfig
    from dirigo.hw_interfaces.beam_attenuator import BeamAttenuator
    from dirigo.hw_interfaces.camera import FrameGrabber, LineCamera
    from dirigo.hw_interfaces.digitizer import Digitizer
    from dirigo.hw_interfaces.encoder import MultiAxisLinearEncoder
    from dirigo.hw_interfaces.hw_interface import HardwareInterface
    from dirigo.hw_interfaces.illuminator import Illuminator
    from dirigo.hw_interfaces.laser import Laser
    from dirigo.hw_interfaces.scanner import (
        FastRasterScanner,
        ObjectiveZScanner,
        SlowRasterScanner,
    )
    from dirigo.hw_interfaces.shutter import Shutter
    from dirigo.hw_interfaces.stage import LinearStage, MultiAxisStage, RotationStage


@lru_cache
def _eps(group: str) -> dict[str, im.EntryPoint]:
    return {ep.name.lower(): ep for ep in im.entry_points().select(group=group)}


class HardwareError(RuntimeError):
    pass


class NotConfiguredError(HardwareError):
    def __init__(self, section: str) -> None:
        super().__init__(f"[{section}] missing in system_config.toml")
        self.section = section


class PluginNotFoundError(HardwareError):
    def __init__(self, group: str, type_name: str, available: list[str]) -> None:
        avail = ", ".join(available) or "none"
        super().__init__(
            f"No plugin '{type_name}' in entry-point group '{group}'. "
            f"Available: {avail}"
        )
        self.group, self.type_name, self.available = group, type_name, available


class PluginInitError(HardwareError):
    def __init__(self, cls: type[HardwareInterface], kwargs: dict) -> None:
        super().__init__(f"Failed to initialize {cls.__name__} with kwargs {kwargs}")
        self.cls, self.kwargs = cls, kwargs


class Hardware:
    """
    Loads hardware specified in system_config.toml and holds references to the
    components.
    """

    def __init__(self, system_config: SystemConfig) -> None:
        self._cfg = system_config

    # --- helper ---
    def _load(self, group: str, **kwargs: object) -> HardwareInterface:
        """
        Lazy-load the concrete driver class registered under *type_name*
        in entry-point *group*, instantiate it with **kw, and return it.
        """
        type_name = kwargs.pop("type", None)
        if not isinstance(type_name, str):
            raise ValueError("Missing or invalid hardware type")

        try:
            cls = _eps(group)[type_name.lower()].load()
        except KeyError as e:
            raise PluginNotFoundError(
                group, type_name, available=list(_eps(group)).copy()
            ) from e

        try:
            return cls(**kwargs)
        except TypeError as e:
            raise PluginInitError(cls, kwargs=kwargs) from e

    # --- hardward devices (lazy loading) ---
    @cached_property
    def digitizer(self) -> Digitizer:
        cfg = self._cfg.digitizer
        if cfg is None:
            raise NotConfiguredError("digitizer")
        return cast("Digitizer", self._load("dirigo_digitizers", **cfg))

    @cached_property
    def fast_raster_scanner(self) -> FastRasterScanner:
        cfg = self._cfg.fast_raster_scanner
        if cfg is None:
            raise NotConfiguredError("fast raster scanner")
        return cast("FastRasterScanner", self._load("dirigo_scanners", **cfg))

    @cached_property
    def slow_raster_scanner(self) -> SlowRasterScanner:
        cfg = self._cfg.slow_raster_scanner
        if cfg is None:
            raise NotConfiguredError("slow raster scanner")
        return cast(
            "SlowRasterScanner",
            self._load(
                "dirigo_scanners",
                fast_scanner=self.fast_raster_scanner,
                **cfg,
            ),
        )

    @cached_property
    def objective_z_scanner(self) -> ObjectiveZScanner:
        cfg = self._cfg.objective_z_scanner
        if cfg is None:
            raise NotConfiguredError("objective z scanner")
        return cast("ObjectiveZScanner", self._load("dirigo_scanners", **cfg))

    @cached_property
    def stages(self) -> MultiAxisStage:
        cfg = self._cfg.stages
        if cfg is None:
            raise NotConfiguredError("stages")
        return cast("MultiAxisStage", self._load("dirigo_stages", **cfg))

    @cached_property
    def rotation_stage(self) -> RotationStage:
        cfg = self._cfg.rotation_stage
        if cfg is None:
            raise NotConfiguredError("rotation stage")
        return cast("RotationStage", self._load("dirigo_stages", **cfg))

    @cached_property
    def preferred_z_motor(self) -> ObjectiveZScanner | LinearStage:
        """Returns the objective z scanner or multi-axis stage z axis."""
        try:
            return self.objective_z_scanner
        except NotConfiguredError:
            pass

        try:
            return self.stages.z
        except NotConfiguredError, NotImplementedError:
            pass

        raise NotConfiguredError("No Z motor")

    @cached_property
    def encoders(self) -> MultiAxisLinearEncoder:
        cfg = self._cfg.encoders
        if cfg is None:
            raise NotConfiguredError("encoders")
        return cast("MultiAxisLinearEncoder", self._load("dirigo_encoders", **cfg))

    @cached_property
    def detectors(self) -> DetectorSet[Detector]:
        cfg = self._cfg.detectors
        if cfg is None:
            raise NotConfiguredError("detectors")
        dset = DetectorSet()
        for det_cfg in cfg.values():
            det = self._load(
                "dirigo_detectors",
                **det_cfg,
                fast_scanner=self.fast_raster_scanner,  # for the Thorlabs ECU
            )
            dset.append(det)
        return dset

    @cached_property
    def frame_grabber(self) -> FrameGrabber:
        cfg = self._cfg.frame_grabber
        if cfg is None:
            raise NotConfiguredError("frame grabber")
        return cast("FrameGrabber", self._load("dirigo_frame_grabbers", **cfg))

    @cached_property
    def line_camera(self) -> LineCamera:
        cfg = self._cfg.line_camera
        if cfg is None:
            raise NotConfiguredError("line camera")
        return cast(
            "LineCamera",
            self._load(
                "dirigo_line_cameras",
                frame_grabber=self.frame_grabber,
                **cfg,
            ),
        )

    @cached_property
    def illuminator(self) -> Illuminator:
        cfg = self._cfg.illuminator
        if cfg is None:
            raise NotConfiguredError("illuminator")
        return cast("Illuminator", self._load("dirigo_illuminators", **cfg))

    @cached_property
    def beam_attenuator(self) -> BeamAttenuator:
        cfg = self._cfg.beam_attenuator
        if cfg is None:
            raise NotConfiguredError("beam attenuator")
        return cast(
            "BeamAttenuator",
            self._load(
                group="dirigo_beam_attenuators",
                rotation_stage=self.rotation_stage,
                **cfg,
            ),
        )

    @cached_property
    def laser(self) -> Laser:
        cfg = self._cfg.laser
        if cfg is None:
            raise NotConfiguredError("laser")
        return cast("Laser", self._load("dirigo_lasers", **cfg))

    @cached_property
    def shutter(self) -> Shutter:
        cfg = self._cfg.shutter
        if cfg is None:
            raise NotConfiguredError("shutter")
        return cast(
            "Shutter",
            self._load(
                group="dirigo_shutters",
                laser=self.laser,  # for laser with built-in shutter
                **cfg,
            ),
        )

    @cached_property
    def laser_scanning_optics(self) -> LaserScanningOptics:
        cfg = self._cfg.laser_scanning_optics
        if cfg is None:
            raise NotConfiguredError("laser scanning optics")
        return LaserScanningOptics(**cfg)

    @cached_property
    def camera_optics(self) -> CameraOptics:
        cfg = self._cfg.camera_optics
        if cfg is None:
            raise NotConfiguredError("camera optics")
        return CameraOptics(**cfg)

    # --- conveniences ---
    # TODO deprecate these methods to restore Hardware as a container/lazy loader
    @property
    def nchannels_enabled(self) -> int:
        """
        Returns the number channels currently enabled on the primary data
        acquisition device.
        """
        if self._cfg.digitizer:
            return sum([channel.enabled for channel in self.digitizer.channels])
        elif self._cfg.line_camera:
            return 1  # monochrome only for now, but RGB cameras should be 3-channel
        else:
            raise RuntimeError("No channels available: lacking digitizer or camera")

    @property
    def nchannels_present(self) -> int:
        """
        Returns the number channels present on the primary data acquisition
        device.
        """
        if self._cfg.digitizer:
            return len(self.digitizer.channels)
        elif self._cfg.line_camera:
            return 1  # monochrome only for now, but RGB cameras should be 3-channel
        else:
            raise RuntimeError("No channels available: lacking digitizer or camera")

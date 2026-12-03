import importlib.metadata as im
from functools import lru_cache
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING, Any, Literal, Optional, overload

from dirigo import io
from dirigo.components.hardware import Hardware
from dirigo.sw_interfaces.display import DisplayPixelFormat

if TYPE_CHECKING:
    from dirigo.plugins.displays import FrameDisplay
    from dirigo.plugins.processors import RollingAverageProcessor
    from dirigo.sw_interfaces import Acquisition, Display, Processor, Writer
    from dirigo.sw_interfaces.acquisition import AcquisitionSpec, Loader
    from dirigo.sw_interfaces.worker import Worker


class PluginError(RuntimeError): ...


@lru_cache
def _load_entry_points(group: str) -> dict[str, type]:
    eps = im.entry_points(group=f"dirigo_{group}s")
    if not eps:
        raise PluginError(f"No entry-points found for group '{group}'.")
    return {ep.name: ep.load() for ep in eps}


class Dirigo:
    """High-level facade for building Dirigo acquisition pipelines."""
    _instance: Optional["Dirigo"] = None
    _init_args: Optional[dict] = None

    def __new__(cls, *a, **k):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self, 
                 system_config_path: Optional[Path | str] = None,
                 *,
                 start_services: bool = False):
        
        cfg = Path(system_config_path or (io.config_path() / "system_config.toml"))
        args = {"system_config_path": cfg, "start_services": bool(start_services)}
        if getattr(self, "_initialized", False):
            if self._init_args and self._init_args != args:
                raise RuntimeError(
                    "Dirigo is a singleton and was already created with "
                    f"{self._init_args}. New args {args} are not allowed."
                )
            return
        
        if not cfg.exists():
            raise FileNotFoundError(
                f"Could not find system configuration file at {cfg}."
            )
        
        self.system_config = io.SystemConfig.from_toml(cfg)
        self.hw = Hardware(self.system_config) 

        self._init_args = args
        self._workers: list[Worker] = []
        self._initialized = True

    def available(self, group: str) -> set[str]:
        """Return available plugin names for a given group."""
        return set(_load_entry_points(group))

    @overload
    def make(self, group: Literal["acquisition"], name: str, *,
             spec: "AcquisitionSpec | str | None" = ...,
             **kw: Any) -> "Acquisition": ...
    
    @overload
    def make(self, group: Literal["loader"], name: str, *,
             file_path: Path) -> "Loader": ...

    @overload
    def make(self, group: Literal["processor"],  name: str, *,
             upstream: "Acquisition | Processor", **kw: Any) -> "Processor": ...
    
    @overload
    def make(self, group: Literal["display"], name: str, *,
             upstream: "Acquisition | Processor",
             pixel_format: DisplayPixelFormat = DisplayPixelFormat.RGB24,
             **kw: Any) -> "Display": ...
    
    @overload
    def make(self, group: Literal["writer"], name: str, *,
             upstream: "Acquisition | Processor", **kw: Any) -> "Writer": ...

    def make(self, group: str, name: str, **kw: Any
             ) -> "Acquisition | Loader | Processor | Display | Writer":
        """
        Make pluggable pipeline elements (acquisitions, processors, writers,
        displays)
        """
        if any(worker.is_alive() for worker in self._workers):
            raise RuntimeError(
                "Cannot create a worker while pipeline workers are running."
            )

        if group not in ("acquisition", "loader", "display", "processor", "writer"):
            raise PluginError(f"Unsupported plugin group '{group}'.")

        plugins = _load_entry_points(group)

        try:
            cls = plugins[name]
        except KeyError:
            raise PluginError(
                f"No {group} plugin named '{name}'. Available: {set(plugins)}"
            )

        if group == "acquisition":
            spec = kw.pop("spec", None)
            if isinstance(spec, str) or spec is None:
                spec = cls.get_specification(spec_name=spec or "default")
            obj = cls(self.hw, self.system_config, spec, **kw)

        elif group == "loader":
            file_path = kw.pop("file_path")
            obj = cls(file_path, **kw)

        else:
            upstream = kw.pop("upstream")
            obj = cls(upstream, **kw)
            upstream.add_subscriber(obj)

        obj._dirigo_group = group
        obj._dirigo_plugin = name
        if hasattr(obj, "thread_name"):
            obj._dirigo_worker = obj.thread_name

        if group in ("acquisition", "loader"):
            self._workers = [obj] # source should be first in worker list
        else:
            self._workers.append(obj)

        return obj
    
    def make_acquisition(self, name: str, **kw: Any) -> "Acquisition":
        return self.make("acquisition", name, **kw)
    
    def make_loader(self, name: str, file_path: Path, **kw: Any) -> "Loader":
        return self.make("loader", name, file_path=file_path, **kw)
    
    @overload
    def make_processor(self, name: Literal["rolling_average"], *,               # type: ignore
                       upstream: "Acquisition | Processor") -> "RollingAverageProcessor": ...
    
    def make_processor(self, name: str, *, upstream, **kw: Any) -> "Processor":
        return self.make("processor", name, upstream=upstream, **kw)
    
    @overload
    def make_display_processor(self, name: Literal["frame"], *,                 # type: ignore
                               upstream: "Acquisition | Processor",
                               pixel_format: DisplayPixelFormat = DisplayPixelFormat.RGB24,
                               color_vector_names: Optional[list[str]] = None,
                               transfer_function_name: Optional[str] = "gamma"
                               ) -> "FrameDisplay": ...
        
    def make_display_processor(self, name: str, *, upstream, **kw: Any) -> "Display":
        return self.make("display", name, upstream=upstream, **kw)
    
    def make_writer(self, name: str, *, upstream, **kw: Any) -> "Writer":
        return self.make("writer", name, upstream=upstream, **kw)

    def start(self) -> None:
        """Start the pipeline's worker threads, with consumers first."""
        if not self._workers:
            raise RuntimeError("No pipeline initialized.")

        for worker in self._workers:
            if worker.ident is not None:
                raise RuntimeError(f"Pipeline worker has already been started: {worker.name}")

        for worker in reversed(self._workers):
            worker.start()

    def stop(self) -> None:
        """Request cancellation of the live workers in the current pipeline."""
        for worker in self._workers:
            if worker.is_alive():
                worker.stop()

    def join(self, timeout: float | None = 5.0) -> None:
        """Wait for started workers using a shared timeout."""
        workers = [worker for worker in self._workers if worker.ident is not None]
        deadline = None if timeout is None else monotonic() + timeout

        for worker in workers:
            remaining = None if deadline is None else max(0.0, deadline - monotonic())
            worker.join(remaining)

        alive = [worker.name for worker in workers if worker.is_alive()]
        if alive:
            raise TimeoutError(f"Pipeline workers still running: {', '.join(alive)}")

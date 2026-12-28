import datetime
import math
import threading
import time
from dataclasses import asdict, dataclass, field
from enum import Enum
from functools import cached_property
from pathlib import Path

import numpy as np
from platformdirs import user_config_dir

from dirigo.components import io, units
from dirigo.components.hardware import NotConfiguredError
from dirigo.components.profiling import timer
from dirigo.hw_interfaces.camera import LineCamera, TriggerModes
from dirigo.hw_interfaces.detector import Detector, DetectorSet
from dirigo.hw_interfaces.digitizer import (
    AuxiliaryIOMode,
    Digitizer,
    DigitizerProfile,
    StreamingMode,
)
from dirigo.hw_interfaces.encoder import MultiAxisLinearEncoder
from dirigo.hw_interfaces.hw_interface import NoBuffers
from dirigo.hw_interfaces.illuminator import Illuminator
from dirigo.hw_interfaces.scanner import (
    FastRasterScanner,
    GalvoScanner,
    ObjectiveZScanner,
    ResonantScanner,
    SlowRasterScanner,
    Waveforms,
)
from dirigo.hw_interfaces.stage import MultiAxisStage
from dirigo.sw_interfaces.acquisition import (
    Acquisition,
    AcquisitionProduct,
    AcquisitionSpec,
    make_jsonable,
)

TWO_PI = 2 * math.pi 


class AxialDirection(Enum):
    POSITIVE = 1
    NEGATIVE = -1

    @property
    def sign(self) -> int:
        return self.value

    @property
    def opposite(self) -> "AxialDirection":
        return AxialDirection(-self.value)


@dataclass
class LineDistortion:
    """
    Quadratic polynomial-based model of line distortion.

    Each set of LineDistortion data should be specific to a scanner magnitude.
    """
    magnification: float = 1.0
    distortion: float = 0.0


@dataclass
class LineGradient:
    """6-deg polynomial approximation for the line gradient across the field."""
    c0: float | tuple = 1.0
    c1: float | tuple = 0.0
    c2: float | tuple = 0.0
    c3: float | tuple = 0.0
    c4: float | tuple = 0.0
    c5: float | tuple = 0.0
    c6: float | tuple = 0.0

    def sample(self, n: int) -> np.ndarray:
        x = np.linspace(-1, 1, n)[:, np.newaxis]
        return self.c0 + self.c1*x + self.c2*x**2 + self.c3*x**3 + self.c4*x**4 + self.c5*x**5 + self.c6*x**6

    @property
    def _nchannels(self) -> int:
        if isinstance(self.c0, tuple):
            return len(self.c0)
        else:
            return 1


# ---------- Runtime objects ----------
@dataclass
class LineAcquisitionRuntimeInfo:
    """
    Makes runtime LineAcquisition info and parameters available.
    """
    start_time: datetime.datetime | None
    line_rate: units.Frequency
    scanner_amplitude: units.Angle
    laser_wavelength: units.Position | None
    laser_intensity_fraction: float | None
    laser_intensity_range: units.PowerRange | None
    digitizer_bit_depth: int
    digitizer_trigger_offset: int
    n_channels: int
    stage_scanner_angle: units.Angle = units.Angle(0)
    line_distortion: LineDistortion = field(default_factory=LineDistortion)
    line_gradient: LineGradient = field(default_factory=LineGradient)

    @classmethod
    def from_acquisition(cls, acquisition: "LineAcquisition"):
        try:
            wavelength = acquisition.hw.laser.wavelength
        except NotConfiguredError:
            wavelength = None

        try:
            laser_intensity_fraction = acquisition.hw.beam_attenuator.fraction
        except NotConfiguredError:
            laser_intensity_fraction = None

        try:
            i_min, i_max = io.load_laser_intensity_calibration(wavelength)
            laser_intensity_range = units.PowerRange(i_min, i_max)
        except FileNotFoundError:
            laser_intensity_range = None
    
        try:
            mag, distort = io.load_line_distortion_calibration(
                line_width=acquisition.spec.line_width,
                name="raster"
            )
            line_distortion = LineDistortion(mag, distort)
        except:
            line_distortion = LineDistortion()

        try:
            coeffs = io.load_line_gradient_calibration(
                line_width=acquisition.spec.line_width,
                name="raster"
            )
            line_gradient = LineGradient(*coeffs)
        except:
            line_gradient = LineGradient()
        
        return cls(
            start_time=datetime.datetime.now(),
            line_rate=acquisition.hw.fast_raster_scanner.frequency,
            scanner_amplitude=acquisition.hw.fast_raster_scanner.amplitude,
            laser_wavelength=wavelength,
            laser_intensity_fraction=laser_intensity_fraction,
            laser_intensity_range=laser_intensity_range,
            digitizer_bit_depth= acquisition.hw.digitizer.bit_depth,
            digitizer_trigger_offset=acquisition.hw.digitizer.acquire.trigger_delay,
            n_channels=sum([c.enabled for c in acquisition.hw.digitizer.channels]),
            stage_scanner_angle=acquisition.hw.laser_scanning_optics.stage_scanner_angle,
            line_distortion=line_distortion,
            line_gradient=line_gradient,
        )
    
    @classmethod
    def from_dict(cls, d: dict):
        try:
            st = datetime.datetime.fromisoformat(d.get("start_time"))
        except TypeError:
            st = None

        laser_wavelength = d.get("laser_wavelength", None)
        if laser_wavelength is not None:
            laser_wavelength = units.Position(laser_wavelength)
        laser_intensity_fraction = d.get("laser_intensity_fraction", None)
        if laser_intensity_fraction is not None:
            laser_intensity_fraction = float(laser_intensity_fraction)
        laser_intensity_range: units.PowerRange | None = d.get("laser_intensity_range", None)
        if laser_intensity_range is not None:
            laser_intensity_range = units.PowerRange(
                min=laser_intensity_range["min"],
                max=laser_intensity_range["max"],
            )

        distortion: dict = d.get("line_distortion", {})

        line_gradient_dict: dict | None = d.get("line_gradient", None)
        if line_gradient_dict is None:
            line_gradient = LineGradient()
        else:
            line_gradient = LineGradient(
                c0=line_gradient_dict.get("c0"),
                c1=line_gradient_dict.get("c1"),
                c2=line_gradient_dict.get("c2"),
                c3=line_gradient_dict.get("c3"),
                c4=line_gradient_dict.get("c4"),
                c5=line_gradient_dict.get("c5"),
                c6=line_gradient_dict.get("c6"),
            )

        return cls(
            start_time=st,
            line_rate=units.Frequency(d['line_rate']),
            scanner_amplitude=units.Angle(d['scanner_amplitude']),
            laser_wavelength=laser_wavelength,
            laser_intensity_fraction=laser_intensity_fraction,
            laser_intensity_range=laser_intensity_range,
            digitizer_bit_depth=int(d['digitizer_bit_depth']),
            digitizer_trigger_offset=int(d['digitizer_trigger_offset']),
            n_channels=int(d['n_channels']),
            stage_scanner_angle=units.Angle(d['stage_scanner_angle']),
            line_distortion=LineDistortion(
                magnification=float(distortion.get("magnification", 1.0)),
                distortion=float(distortion.get("distortion", 0.0)),
            ),
            line_gradient=line_gradient,
        )
    
    def to_dict(self) -> dict:
        """Make dictionary for serialization."""
        return {
            name: make_jsonable(val)
            for name, val in self.__dict__.items()
            if not name.startswith("_")
        }


@dataclass
class CameraAcquisitionRuntimeInfo:
    start_time: datetime.datetime | None
    camera_bit_depth: int
    n_channels: int
    frame_grabber_bytes_per_pixel: int | None = None
    stage_camera_angle: units.Angle | None = None
    line_distortion: LineDistortion = field(default_factory=LineDistortion)
    line_gradient: LineGradient = field(default_factory=LineGradient)

    @classmethod
    def from_acquisition(cls, acq: "LineCameraAcquisition"):
        fg_bpp: int | None = (
            acq.hw.frame_grabber.bytes_per_pixel
            if hasattr(acq.hw, "frame_grabber") and acq.hw.frame_grabber is not None
            else None
        )

        return cls(
            start_time=datetime.datetime.now(),
            camera_bit_depth=acq.hw.line_camera.bit_depth,
            n_channels=3 if fg_bpp > 2 else 1, # either RGB or 8-16 bit mono
            frame_grabber_bytes_per_pixel=fg_bpp,
            stage_camera_angle=acq.hw.camera_optics.stage_camera_angle,
        )

    @classmethod
    def from_dict(cls, d: dict):
        try:
            st = datetime.datetime.fromisoformat(d.get("start_time"))
        except TypeError:
            st = None
            
        return cls(
            start_time=st,
            camera_bit_depth=int(d['camera_bit_depth']),
            n_channels=int(d["n_channels"]),
            frame_grabber_bytes_per_pixel=(
                int(d["frame_grabber_bytes_per_pixel"])
                if d.get("frame_grabber_bytes_per_pixel") is not None
                else None
            ),
            stage_camera_angle=units.Angle(d['stage_camera_angle']),
        )
    
    def to_dict(self) -> dict:
        """Make dictionary for serialization."""
        return {
            name: make_jsonable(val)
            for name, val in self.__dict__.items()
            if not name.startswith("_")
        }


# ---------- 0-D acquisitions ----------
class SampleAcquisitionSpec(AcquisitionSpec):
    def __init__(
        self,
        record_length: int,
        digitizer_profile: str = "default_profile",
        trigger_delay: int = 0,
        records_per_buffer: int = 8,
        buffers_per_acquisition: float = float('inf'),
        buffers_allocated: int = 4,
        **kwargs
    ) -> None:
        
        self.digitizer_profile = digitizer_profile
        self.trigger_delay = trigger_delay
        self.record_length = record_length
        try:
            self.records_per_buffer = records_per_buffer
        except AttributeError:
            pass # if subclass implements a property for `records_per_buffer`

        # Validate buffers per acquisition (-1 means infinite)
        if (buffers_per_acquisition == float('inf') 
            or buffers_per_acquisition in ["inf", "infinity"]
            or buffers_per_acquisition == -1):
            self.buffers_per_acquisition = -1
        elif isinstance(buffers_per_acquisition, int) and buffers_per_acquisition > 0:
            self.buffers_per_acquisition = buffers_per_acquisition
        else:
            raise ValueError("`buffers_per_acquisition` must be 'inf' or > 0.")

        self.buffers_allocated = buffers_allocated

    
class SampleAcquisition(Acquisition):
    """
    Fundamental Acquisition type for Digitizer. Acquires a number of digitizer 
    samples at some rate. Should be independent of any spatial semantics.
    """
    required_resources = [Digitizer,]
    spec_location = io.config_path() / "acquisition/sample"
    Spec: type[SampleAcquisitionSpec] = SampleAcquisitionSpec

    def __init__(self, hw, system_config, spec, 
                 thread_name: str = "Sample acquisition"):
        super().__init__(hw, system_config, spec, thread_name) # sets up thread, inbox, stores hw, checks resources
        self.spec: SampleAcquisitionSpec # to refine type hints    
        self.active = threading.Event()  # to indicate data acquisition occuring, TODO should this be put in Acquisition.__init__?

        self.hw.digitizer.load_profile(profile_name=self.spec.digitizer_profile)
    
    def configure_digitizer(self):
        """
        Sets record and buffer settings.

        Record and buffer settings, such as record length, number of records per
        buffer, etc. are automatically calculated for the profile, acquisition
        specificiaton, and other system properties.
        """
        acq = self.hw.digitizer.acquire # for brevity

        # Configure acquisition timing and sizes
        acq.trigger_delay = self.trigger_delay
        acq.record_length = self.record_length
        acq.records_per_buffer = self._records_per_buffer
        acq.buffers_per_acquisition = self.spec.buffers_per_acquisition
        acq.buffers_allocated = self.spec.buffers_allocated

        acq.timestamps_enabled = True  # Always enable timestamps
    
    def _work(self):
        # TODO, should start and stop digitizer, set `active` event
        # 1) configure digitizer
        raise NotImplementedError 

    @property
    def trigger_delay(self) -> int:
        """
        Acquisition start delay, in sample periods.
        
        Subclassses can override this to synchronize with other hardware.
        """
        return self.spec.trigger_delay
    
    @property
    def _records_per_buffer(self) -> int:
        """
        Number of records (triggered multi-sample acquisitions) per buffer.
        
        Subclasses should shadow this method to provide more specific behavior.
        """
        return self.spec.records_per_buffer
    
    @property
    def record_length(self) -> int:
        """
        Acquisition record length, in sample periods.
        
        Subclassses should shadow this method to provide more specific behavior.
        """
        return self.spec.record_length
    
    @property
    def digitizer_profile(self) -> DigitizerProfile:
        return self.hw.digitizer.profile
    
    @classmethod
    def get_specification(cls, spec_name = "default") -> SampleAcquisitionSpec:
        return super().get_specification(spec_name) # type: ignore


class LineCameraAcquisitionSpec(AcquisitionSpec):
    """Specification for a line scan camera acquisition.
    
    Note: not meant to convey spatial/spectral semantics. Use subclasses
    LineCameraLineAcquisition for one or more physical lines or 
    LineCameraSpectrumAcquisition for one or more spectral measurements
    """
    def __init__(self,
                 integration_time: units.Time | str, # e.g. "1 ms"
                 line_period: units.Time | str, # TODO allow either line_rate or line_period
                 pixels_per_line: int,
                 lines_per_buffer: int,
                 buffers_per_acquisition: int = 1, # -1 codes for unlimited
                 roi_start_pixel: int = 0,
                 **kwargs
                 ):
        super().__init__()

        self.integration_time = units.Time(integration_time)
        self.line_period = units.Time(line_period)
        if not isinstance(roi_start_pixel, int) or roi_start_pixel < 0:
            raise ValueError("ROI start pixel must be an integer > 0")
        self.roi_start_pixel = roi_start_pixel
        if not isinstance(pixels_per_line, int):
            raise ValueError("Pixel per line must be an integer")
        self.pixels_per_line = pixels_per_line
        if not isinstance(lines_per_buffer, int):
            raise ValueError("Lines per buffer must be an integer")
        self.lines_per_buffer = lines_per_buffer
        if not isinstance(buffers_per_acquisition, int):
            raise ValueError("Buffers per acquisition must be an integer")
        self.buffers_per_acquisition = buffers_per_acquisition


class LineCameraAcquisition(Acquisition):
    """
    Base acquisition class for a line-scan camera (i.e. linear array sensor)
    
    Use subclasses to provide spatial/spectral semantics.
    """
    required_resources = [LineCamera,]
    spec_location = io.config_path() / "acquisition/line_camera"
    Spec = LineCameraAcquisitionSpec

    def __init__(self, hw, system_config, spec,
                 thread_name: str = "Line-scan camera acquisition"):
        super().__init__(hw, system_config, spec, thread_name) # sets up thread, inbox, stores hw, checks resources
        self.spec: LineCameraAcquisitionSpec

        # Set line camera properties (related to spec)
        self.configure_camera() # TODO, should it be configure frame grabber?
        self.hw.frame_grabber.prepare_buffers(nbuffers=4)

        # Load camera profile (device-specific)
        self.hw.line_camera.load_profile()

        self.runtime_info = CameraAcquisitionRuntimeInfo.from_acquisition(self)
        self.camera_profile = [] # TODO need to fix this, is it needed?

        self.active = threading.Event()  # to indicate data acquisition occuring

    def configure_camera(self, trigger_mode: str = "free run"):
        """Configure camera and framegrabber."""
        grabber = self.hw.frame_grabber
        cam = self.hw.line_camera

        cam.integration_time = self.spec.integration_time

        if trigger_mode == "free run":
            cam.trigger_mode = TriggerModes.FREE_RUN
            cam.line_period = self.spec.line_period
        elif trigger_mode == "external trigger":
            cam.trigger_mode = TriggerModes.EXTERNAL_TRIGGER
            # there's no definite line period for external triggering
        else:
            raise ValueError(f"Unsupported trigger mode: {trigger_mode}")
        # TODO add profile settings: gain, offsets, etc.

        # set ROI size based on Spec
        grabber.roi_left = self.spec.roi_start_pixel
        grabber.roi_width = self.spec.pixels_per_line
        self.hw.frame_grabber.lines_per_buffer = self.spec.lines_per_buffer

    @property
    def line_rate(self) -> units.Frequency:
        """Inverse line period (if provided)"""
        return units.Frequency(1 / self.spec.line_period)
    
    def _get_free_product(self) -> AcquisitionProduct:
        return super()._get_free_product() # type: ignore

    def _work(self):
        # Set up acquisition buffer pool
        shape = self.hw.frame_grabber._buffers[0].buffer.shape # TODO add some sort of shape/dtype to API for framegrabber
        dtype = self.hw.frame_grabber._buffers[0].buffer.dtype
        self._init_product_pool(n=4, shape=shape, dtype=dtype) 

        self.hw.frame_grabber.start()
        self.active.set() # signals active recording

        try:
            acq_product = self._get_free_product()
            bpa = self.spec.buffers_per_acquisition

            while not self._stop_event.is_set():
                # for finite acquisition, stop when recorded set number of buffers
                if bpa != -1 and self.hw.frame_grabber.buffers_acquired >= bpa: # bpa != -1 codes for finite
                    break 

                try:               
                    self._get_buffer_data(acq_product=acq_product)
                    self._publish(acq_product)

                    if self._stop_after_next.is_set():
                        break

                    acq_product = self._get_free_product() # Get a fresh buffer

                except NoBuffers:
                    time.sleep(0.001)
            
        finally:
            self.cleanup()

    def _get_buffer_data(self, acq_product):
        # Shadow this in subclasses to add metadata to acquisition product (ie positions, timestamps, etc)
        self.hw.frame_grabber.get_next_completed_buffer(acq_product)

    def cleanup(self):
        self._publish(None) # sentinel that shuts down downstream Workers
        self.hw.frame_grabber.stop()
        
        

# ---------- 1-D acquisitions ----------
class LineAcquisitionSpec(SampleAcquisitionSpec): 
    """Specification for a point-scanned line acquisition"""
    MAX_PIXEL_SIZE_ADJUSTMENT = 0.01
    def __init__(
        self,
        line_width: units.Position | str,
        pixel_size: units.Position | str,
        lines_per_buffer: int,
        line_duty_cycle: float,
        bidirectional_scanning: bool = False,
        pixel_time: str | None = None, # e.g. "1 μs"
        **kwargs
    ):
        kwargs.pop("record_length", None)
        super().__init__(record_length=0, **kwargs)
        
        self.bidirectional_scanning = bidirectional_scanning 
        if pixel_time:
            self.pixel_time = units.Time(pixel_time)
        else:
            self.pixel_time = None # None codes for non-constant pixel time (ie resonant scanning)
        self.line_width = units.Position(line_width)
        psize = units.Position(pixel_size)

        # Adjust pixel size such that line_width/pixel_size is an integer
        self.pixel_size = self.line_width / round(self.line_width / psize)
        if abs(self.pixel_size - psize) / psize > self.MAX_PIXEL_SIZE_ADJUSTMENT:
            raise ValueError(
                f"To maintain integer number of pixels in line, required adjusting " \
                f"the pixel size by more than pre-specified limit: {100*self.MAX_PIXEL_SIZE_ADJUSTMENT}%"
            )

        if not (0 < line_duty_cycle <= 1):
            raise ValueError(f"Invalid line duty cycle, got {line_duty_cycle}. "
                             "Must be between 0.0 and 1.0 (upper bound incl.)")
        self.line_duty_cycle = line_duty_cycle
        self.lines_per_buffer = lines_per_buffer

    # Convenience properties
    @property
    def records_per_buffer(self) -> int:
        """
        Returns the number of records (i.e. triggered recordings) per buffer.

        A value < lines_per_buffer indicates that data for multiple lines is 
        contained in each record (e.g. bi-directional scanning).
        """
        if self.bidirectional_scanning:
            return self.lines_per_buffer // 2
        else:
            return self.lines_per_buffer
        
    @property
    def pixels_per_line(self) -> int:
        """
        Returns the number of pixels per line.

        If the line width is not divisible by pixel size, rounds to nearest 
        integer pixel.
        """
        return round(self.line_width / self.pixel_size)


class LineAcquisition(SampleAcquisition):
    required_resources = [Digitizer, DetectorSet, FastRasterScanner]
    optional_resources = [MultiAxisStage, ObjectiveZScanner]
    spec_location = Path(user_config_dir("Dirigo")) / "acquisition/line"
    Spec: type[LineAcquisitionSpec] = LineAcquisitionSpec
    
    def __init__(self, hw, system_config, spec,
                 thread_name: str = "Line acquisition"):
        """Initialize a line acquisition worker."""
        # Tip: since this method runs on main thread, limit to HW init tasks 
        # that will return fast, prepend slower tasks to run method
        super().__init__(hw, system_config, spec, thread_name) # sets up thread, inbox, stores hw, checks resources
        self.spec: LineAcquisitionSpec # to refine type hints  
        self._turn_off_scanner_on_finish: bool = True # flag can be flipped to leave scanner on after finishing (helps w/ res scanner stability)

        # for brevity
        fast_scanner = self.hw.fast_raster_scanner
        optics = self.hw.laser_scanning_optics
        digi = self.hw.digitizer

        if isinstance(fast_scanner, GalvoScanner):
            # For galvo scanning, most parameters are adjustable
            if self.spec.pixel_time is None:
                raise ValueError("Specification must define a pixel (dwell) time.")
            
            # if the sample clock rate is unset, then use 1/pixel period
            if digi.sample_clock.rate is None:          
                digi.sample_clock.rate = units.SampleRate(1 / self.spec.pixel_time)
            
            fast_scanner.amplitude = optics.object_position_to_scan_angle(
                self.spec.line_width
            )

            # if fast scanner AO sample rate not specified, assume clocked from digitizer AI clock
            if (fast_scanner._ao_sample_rate is None) or (fast_scanner._co_task): # TODO, this is a little hacky:
                fast_scanner._ao_sample_rate = digi.sample_clock.rate

            # Fast axis period should be multiple of digitizer sample resolution
            T_exact = self.spec.pixel_time * self.spec.pixels_per_line / self.spec.line_duty_cycle

            # Fast axis period should be multiple of ao sample resolution
            dt = units.Time(digi.acquire.record_length_step / fast_scanner._ao_sample_rate) 
            T_rounded = round(T_exact / dt) * dt
            fast_scanner.frequency = 1 / T_rounded 
            if self.spec.bidirectional_scanning:
                fast_scanner.waveform = Waveforms.LINEAR_BIDIRECTIONAL
            else:
                fast_scanner.waveform = Waveforms.LINEAR_UNIDIRECTIONAL
            fast_scanner.ramp_time_fraction = self.spec.line_duty_cycle + 0.02 # adds 2% extra ramp time to allow settling
        
        elif isinstance(fast_scanner, ResonantScanner):
            # for res scanner most parameters are fixed: frequency, waveform, duty cycle 
            # adjustable: amplitude
            spatial_fill_fraction = np.sin(np.pi/2 * self.spec.line_duty_cycle)
            extended_scan_width = units.Position(
                self.spec.line_width / spatial_fill_fraction)
            fast_scanner.amplitude = optics.object_position_to_scan_angle(
                extended_scan_width
            )
            # immediately start scanner, since it requires some time to settle
            if not fast_scanner.running:
                fast_scanner.start() 

            digi.aux_io.configure_mode(AuxiliaryIOMode.OUT_TRIGGER)
            
        # Scanner settings implemented, configure digitizer acquisition params
        self.configure_digitizer()

        # Capture runtime info
        self.runtime_info = LineAcquisitionRuntimeInfo.from_acquisition(self)

    def _work(self):
        digi = self.hw.digitizer # for brevity

        # Enable detectors
        for detector in self.hw.detectors:
            try:
                detector.enabled = True
            except NotImplementedError:
                pass

        # Set up acquisition buffer pool, TODO can this be moved to __init__?
        shape = (
            self._records_per_buffer, 
            digi.acquire.record_length,
            digi.acquire.n_channels_enabled
        )
        dtype = np.int8 if self.hw.digitizer.bit_depth <= 8 else np.int16
        self._init_product_pool(n=4, shape=shape, dtype=dtype)

        # Start scanner & digitizer
        if isinstance(self.hw.fast_raster_scanner, ResonantScanner):
            # fast_scanner.start() # NOTE moved up to __init__

            # pause for a while to allow scanner to reach steady state NOTE this might be redundant now that start occurs in __init__
            # if hasattr(self.hw.fast_raster_scanner, 'response_time'):
            #     time.sleep(self.hw.fast_raster_scanner.response_time)

            digi.acquire.start() # This includes the buffer allocation

        elif isinstance(self.hw.fast_raster_scanner, GalvoScanner):
            # The start order of Digitizer and Galvo are dependent on the configuration:
            # Alazar/Teledyne + NI AO:  NI freeruns and triggers Alazar (enable A/T first)
            # NI AI           + NI AO:  AI freeruns and clocks AO (AI starts after AO is enabled)
            # NI CI           + NI AO:  AO freeruns and clocks CI (CI starts first)

            digi.acquire.start()
            self.hw.fast_raster_scanner.start(
                digitizer           = digi,
                pixels_per_period   = self.spec.pixels_per_line,
                periods_per_write   = self._records_per_buffer
            )

        try:
            self.hw.shutter.open()
        except NotConfiguredError:
            pass

        self.active.set()

        try:
            bpa = self.spec.buffers_per_acquisition
            while not self._stop_event.is_set():
                if bpa != -1 and digi.acquire.buffers_acquired >= bpa: # bpa=-1 codes for infinite
                    break

                with timer("get_free_product"):
                    acq_product = self._get_free_product()

                with timer("get_next_completed_buffer"):
                    digi.acquire.get_next_completed_buffer(
                        acq_buffer  = acq_product,
                        timeout     = 3 / self.buffer_rate      # timeout in 3 x expected frame/buffer rate
                    )

                try:
                    if self.hw.stages or self.hw.preferred_z_motor:
                        with timer("read_positions"):
                            acq_product.positions = self.read_positions()
                except NotConfiguredError:
                    pass

                self._publish(acq_product)

                print(f"Acquired {digi.acquire.buffers_acquired} {"" if bpa==-1 else f"of {bpa}"} ")

                if self._stop_after_next.is_set():
                    break

        finally:
            self.cleanup()

    def cleanup(self):
        """Closes resources started during the acquisition."""
        # Close shutter
        try:
            self.hw.shutter.close()
        except NotConfiguredError:
            pass

        # Disable detectors
        for detector in self.hw.detectors:
            detector: Detector
            try:
                detector.enabled = False
            except NotImplementedError:
                pass

        try:
            self.hw.digitizer.acquire.stop()
            #self.hw.digitizer.aux_io.configure_mode(AuxiliaryIOMode.DISABLE) # TESTING THIS
        except:
            pass  # TODO, remove these try except blocks
        try:
            if self._turn_off_scanner_on_finish: self.hw.fast_raster_scanner.stop()
        except:
            pass

        # Put None into queue to signal to subscribers that we are finished
        self._publish(None)

    def stop(self, drain: bool = False, turn_off_scanner: bool = True):
        self._turn_off_scanner_on_finish = turn_off_scanner
        super().stop(drain)

    def read_positions(self):
        """Subclasses can override this method to provide position readout from
        stages or linear position encoders."""
        positions = []
        try:
            positions.append(self.hw.stages.x.position)
            positions.append(self.hw.stages.y.position)
        except (KeyError, AttributeError): pass

        try:
            positions.append(self.hw.preferred_z_motor.position)
        except (KeyError, AttributeError): pass
        
        return tuple(positions) if len(positions) else None

    @cached_property
    def trigger_delay(self) -> int:
        """
        Acquisition start delay, in sample periods. Rounds to the nearest
        digitizer-compatible increment.
        """
        # if self.spec.bidirectional_scanning:
        #     delay_duration = 0  
        # else:
        #     nominal_period = 1 / self.hw.fast_raster_scanner.frequency
        #     delay_duration = nominal_period * (1 - self.spec.line_duty_cycle) / 2

        # delay_length = delay_duration * self.digitizer_profile.sample_clock.rate

        # # Round 
        # step = self.hw.digitizer.acquire.post_trigger_delay_step
        # return step * round(delay_length / step)
        return 0
    
    @property
    def record_length(self) -> int:
        """
        Acquisition record length, in sample periods. Rounds up to the nearest
        digitizer-compatible increment.
        """
        fast_scanner = self.hw.fast_raster_scanner
        digitizer_rate = self.digitizer_profile.sample_clock.rate
        rlr = self.hw.digitizer.acquire.record_length_step

        if self.hw.digitizer.streaming_mode == StreamingMode.TRIGGERED:
            nominal_period = 1 / fast_scanner.frequency

            if self.spec.bidirectional_scanning:
                rearm_length = 128 # TODO specify this programmatically
                record_duration = nominal_period * (1 + self.spec.line_duty_cycle) / 2

                shortest_period = nominal_period / (1 + fast_scanner.frequency_error) # e.g. fastest scanner frequency, given the estimated error
                record_length = shortest_period * digitizer_rate - rearm_length - self.trigger_delay
            
            else:
                if hasattr(fast_scanner, 'input_delay'):
                    delay = fast_scanner.input_delay
                else: 
                    delay = units.Time(0)

                if not hasattr(fast_scanner, "ramp_time_fraction"):
                    # unidirectional but scanner doesn't support arbitrary asymmetric waveform, so halve the period
                    record_duration = nominal_period / 2.0
                else:
                    record_duration = nominal_period * self.spec.line_duty_cycle + delay

                record_length = record_duration * digitizer_rate
                
        elif self.hw.digitizer.streaming_mode == StreamingMode.CONTINUOUS:
            # For continuous streaming, we record 100% of the time (including flyback) 
            nominal_period = units.Time(1 / self.hw.fast_raster_scanner.frequency)
            record_length = nominal_period * digitizer_rate

        else:
            raise RuntimeError(f"Unsupported digitizer streaming mode: {self.hw.digitizer.streaming_mode}.")
        
        # Round record length up to the nearest allowable size
        record_length = rlr * math.ceil(record_length / rlr) 

        if record_length < self.hw.digitizer.acquire.record_length_minimum:
            rlm = self.hw.digitizer.acquire.record_length_minimum
            raise RuntimeError(
                f"Tried setting digitizer record length {record_length}. "
                f"Below below minimum, {rlm}."
            )
        
        return record_length
    
    @cached_property
    def buffer_rate(self) -> units.Frequency:
        return self.runtime_info.line_rate / self._records_per_buffer
    
    @classmethod
    def get_specification(cls, spec_name = "default") -> LineAcquisitionSpec:
        return super().get_specification(spec_name) # type: ignore


class LineCameraLineAcquisitionSpec(LineCameraAcquisitionSpec):
    def __init__(self, 
                 line_width: units.Position | str,
                 pixel_size: units.Position | str,  
                 integration_time: units.Time | str,
                 line_period: units.Time | str,
                 lines_per_buffer: int,               
                 **kwargs):
        """
        Specify a line scan camera 1-D line acquisition.
        Note: `line_width` will be adjusted such that it is divisible by `pixel_size`
        """
        self.pixel_size = units.Position(pixel_size)

        lw = units.Position(line_width)
        pixels_per_line = round(lw / self.pixel_size)
        self.line_width = units.Position(pixels_per_line * self.pixel_size)

        super().__init__(
            integration_time=integration_time,
            line_period=line_period,
            pixels_per_line=pixels_per_line,
            lines_per_buffer=lines_per_buffer,
            **kwargs
        )


class LineCameraLineAcquisition(LineCameraAcquisition):
    """
    """
    required_resources = [LineCamera, Illuminator, MultiAxisLinearEncoder] # encoder may be optional
    spec_location = io.config_path() / "acquisition/line_camera_line"
    Spec = LineCameraLineAcquisitionSpec

    def __init__(self, hw, system_config, spec,
                 thread_name: str = "Line scan camera line acquisition"):
        super().__init__(hw, system_config, spec, thread_name) # sets up thread, inbox, stores hw, checks resources
        self.spec: LineCameraLineAcquisitionSpec

    def configure_camera(self):
        """Configure camera and framegrabber."""
        super().configure_camera() # sets integration time, trigger mode, lines per buffer, etc.

        # set ROI size based on line spec, assumed ROI centered in array
        obj_pixel_size = self.hw.line_camera.pixel_size / self.hw.camera_optics.magnification # TODO, switch if object pixel size already set
        roi_width = round(self.spec.line_width / obj_pixel_size)
        self.hw.frame_grabber.roi_width = roi_width
        self.hw.frame_grabber.roi_left = (self.hw.frame_grabber.pixels_width - roi_width) // 2

    @property
    def axis(self) -> str:
        """Axis of the array of pixels"""
        return self.hw.line_camera.axis

    # run() - unchanged from base class, but shadow _get_buffer_data to add functionality

    def _get_buffer_data(self, acq_product: AcquisitionProduct):
        self.hw.frame_grabber.get_next_completed_buffer(acq_product)
        acq_product.positions = self._read_positions()
    
    def _read_positions(self):
        """ Read positions, if stage/z scanner available. """
        positions = []
        try:
            positions.append(self.hw.stages.x.position)
            positions.append(self.hw.stages.y.position)
        except (KeyError, AttributeError): pass

        try:
            positions.append(self.hw.preferred_z_motor.position)
        except (KeyError, AttributeError): pass
        
        return tuple(positions) if len(positions) else None

    def cleanup(self):
        super().cleanup()



# ---------- 2-D acquisitions ----------
# (for 2-D line camera acquisitions, see separate package "dirigo-strip-acquisition")
class FrameAcquisitionSpec(LineAcquisitionSpec):
    """Specifications for frame series acquisition"""
    MAX_PIXEL_HEIGHT_ADJUSTMENT = 0.01
    def __init__(self, 
                 frame_height: str | units.Position, 
                 frames_per_acquisition: int,
                 pixel_height: str | units.Position = "", # leave empty to set pixel height = width
                 **kwargs):
        # set some parameters early so line_per_frame property can work properly
        self.pixel_size = kwargs["pixel_size"]
        self.bidirectional_scanning = kwargs["bidirectional_scanning"]
        
        self.frame_height = units.Position(frame_height)
        if pixel_height == "":
            p_height = units.Position(self.pixel_size)
        else:
            p_height = units.Position(pixel_height)

        self.pixel_height = self.frame_height / round(self.frame_height / p_height)
        if abs(self.pixel_height - p_height) / p_height > self.MAX_PIXEL_HEIGHT_ADJUSTMENT:
            raise ValueError(
                f"To maintain integer number of pixels in frame height, required adjusting " \
                f"the pixel height by more than pre-specified limit: {100*self.MAX_PIXEL_HEIGHT_ADJUSTMENT}%"
            )
        
        # Just in case, remove these entries from kwargs
        kwargs.pop("lines_per_buffer", None)
        kwargs.pop("buffers_per_acquisition", None)
        
        super().__init__(
            lines_per_buffer            = self.lines_per_frame,
            buffers_per_acquisition     = frames_per_acquisition,
            **kwargs)
        
        self.frames_per_acquisition = frames_per_acquisition

    @property
    def lines_per_frame(self) -> int:
        """Returns the number of lines per frame.
        
        Rounds to nearest integer line number or multiple of 2 if bidirectional scanning.
        """
        if self.bidirectional_scanning:
            return 2 * round(self.frame_height / self.pixel_height / 2)
        else:
            return round(self.frame_height / self.pixel_height)


class FrameAcquisition(LineAcquisition):
    required_resources = [Digitizer, DetectorSet, FastRasterScanner, SlowRasterScanner]
    optional_resources = [MultiAxisStage, ObjectiveZScanner]
    spec_location = Path(user_config_dir("Dirigo")) / "acquisition/frame"
    Spec: type[FrameAcquisitionSpec] = FrameAcquisitionSpec

    def __init__(self, hw, system_config, spec: FrameAcquisitionSpec, 
                 thread_name: str = "Frame Acquisition"):
        super().__init__(hw, system_config, spec, thread_name)
        self.spec: FrameAcquisitionSpec # to refine type hints

        # Set up slow scanner, fast scanner is already set up in super().__init__()
        self.hw.slow_raster_scanner.amplitude = \
            self.hw.laser_scanning_optics.object_position_to_scan_angle(spec.frame_height)
        self.hw.slow_raster_scanner.frequency = (
            self.hw.fast_raster_scanner.frequency / self._records_per_buffer
        )
        self.hw.slow_raster_scanner.waveform = Waveforms.LINEAR_UNIDIRECTIONAL # only support slow axis uni-di
        self.hw.slow_raster_scanner.ramp_time_fraction = (
            1 - self._flyback_periods / self._records_per_buffer
        )

    @property
    def _flyback_periods(self) -> int:
        p: units.Time = 1 / self.hw.fast_raster_scanner.frequency
        if self.hw.slow_raster_scanner.flyback_time is None:
            # If flyback time is not available, assume something reasonable
            flyback_time = 10 * p
        else:
            flyback_time = self.hw.slow_raster_scanner.flyback_time
        return round(flyback_time / p)

    @property
    def _records_per_buffer(self) -> int:
        if self.spec.bidirectional_scanning:
            return (self.spec.lines_per_frame // 2) + self._flyback_periods
        else:
            return self.spec.lines_per_frame + self._flyback_periods

    def _work(self):
        self.hw.slow_raster_scanner.start(
            periods_per_frame=self._records_per_buffer
        )

        super()._work() # Most work is done by LineAcquisition._work() method

    def cleanup(self):
        """Extends LineAcquisition's cleanup method to stop both slow axis and fast"""
        super().cleanup()
        # LineAcquisition's cleanup (ie super().cleanup()):
        # self.hw.digitizer.acquire.stop()
        # self.hw.fast_raster_scanner.stop()

        # # Put None into queue to signal to subscribers that we are finished
        # self.publish(None)

        self.hw.slow_raster_scanner.stop()

        self.hw.slow_raster_scanner.park()
        try:
            self.hw.fast_raster_scanner.park()
        except NotImplementedError:
            pass # Scanners like resonant scanners can't be parked.

    @classmethod
    def get_specification(cls, spec_name = "default") -> FrameAcquisitionSpec:
        return super().get_specification(spec_name) # type: ignore
        

# ---------- 3-D acquisitions ----------
class StackAcquisitionSpec(FrameAcquisitionSpec):
    """Common Z-stack geometry, independent of how the axial motion is driven."""
    def __init__(self, 
                 z_range: dict | units.PositionRange,  
                 depth_spacing: str | units.Position,
                 z_direction: str | AxialDirection = AxialDirection.POSITIVE,
                 **kwargs):
        kwargs['frames_per_acquisition'] = -1   # allow unlimited frames in child FrameAcquisition
        super().__init__(**kwargs)

        if isinstance(z_range, units.PositionRange):
            self.z_range = z_range
        else:
            self.z_range = units.PositionRange(**z_range)

        self.depth_spacing = units.Position(depth_spacing)
        if self.depth_spacing <= 0:
            raise ValueError("Stack depth spacing must be greater than 0.")

        if isinstance(z_direction, AxialDirection):
            self.z_direction = z_direction
        else:
            self.z_direction = AxialDirection[str(z_direction).upper()]


class StepAndHoldStackSpec(StackAcquisitionSpec):
    """Step the Z axis during a sacrificial-frame window, then hold while acquiring."""
    def __init__(self,
                 published_frames_per_step: int = 1,    # increase for averaging
                 discarded_frames_per_step: int = 1,
                 **kwargs):
        super().__init__(**kwargs)

        pfps = int(published_frames_per_step)
        if pfps < 1:
            raise ValueError(f"published_frames_per_step must be > 0, got {pfps}")
        self.published_frames_per_step = pfps

        dfps = int(discarded_frames_per_step)
        if dfps < 0:
            raise ValueError(f"discarded_frames_per_step must be >=0, got {dfps}")
        self.discarded_frames_per_step = dfps


class ContinuousStackSpec(StackAcquisitionSpec):
    """Constant-velocity Z sweep; one frame per depth. No per-step frame counts."""
    def __init__(self, n_volumes: int = 1, lead_in_depths: int = 3, **kwargs):
        super().__init__(**kwargs)

        n_volumes = int(n_volumes)
        if n_volumes < 1:
            raise ValueError("n_volumes must be >= 1")
        self.n_volumes = n_volumes

        lead_in_depths = int(lead_in_depths)
        if lead_in_depths < 0:
            raise ValueError("lead_in_depths must be >= 0")
        self.lead_in_depths = lead_in_depths


class StackAcquisition(Acquisition):
    required_resources = [Digitizer, FastRasterScanner, SlowRasterScanner, ObjectiveZScanner]
    optional_resources = [MultiAxisStage,]
    spec_location = Path(user_config_dir("Dirigo")) / "acquisition/stack"
    Spec: type[StackAcquisitionSpec] = StackAcquisitionSpec

    def __init__(self, hw, system_config, spec):
        super().__init__(hw, system_config, spec)
        self.spec: StackAcquisitionSpec # to refine type hints
        self._z_axis = self.hw.preferred_z_motor # for brevity

        self._original_z_position = self._z_axis.position
        self._original_z_velocity = self._z_axis.max_velocity
        self._original_z_acceleration = self._z_axis.acceleration

        # Set up child FrameAcquisition & subscribe to it
        self._frame_acquisition = FrameAcquisition(hw, system_config, self.spec)
        self._frame_acquisition.add_subscriber(self)

    def _receive_product(self, 
                         block: bool = True, 
                         timeout: float | None = None) -> AcquisitionProduct:
        return super()._receive_product(block, timeout) # type: ignore

    def _discard(self, n: int) -> None:
        """Receive and drop n frames (e.g. sacrificial frames)."""
        for _ in range(n):
            with self._receive_product():
                pass

    @property
    def n_depths(self) -> int:
        r_prime = self.spec.z_range.range + self.spec.depth_spacing / 1e6
        return math.ceil(r_prime / self.spec.depth_spacing)

    def _work(self):
        raise NotImplementedError

    # Typing refinements
    @property
    def digitizer_profile(self) -> DigitizerProfile:
        return self.hw.digitizer.profile
    
    @property
    def runtime_info(self) -> LineAcquisitionRuntimeInfo:
        return self._frame_acquisition.runtime_info
    
    @classmethod
    def get_specification(cls, spec_name = "default") -> StackAcquisitionSpec:
        return super().get_specification(spec_name) # type: ignore


class StepAndHoldStackAcquisition(StackAcquisition):
    """Step during a sacrificial-frame period, then hold and save frames."""
    Spec: type[StepAndHoldStackSpec] = StepAndHoldStackSpec

    def __init__(self, hw, system_config, spec):
        super().__init__(hw, system_config, spec)
        self.spec: StepAndHoldStackSpec  # refine type hints

        # Prepare Z stage
        self._z_axis.move_to(self.z_undershoot, blocking=True)

    @classmethod
    def get_specification(cls, spec_name = "default") -> StepAndHoldStackSpec:
        return super().get_specification(spec_name) # type: ignore
    
    @property
    def _z_start(self) -> units.Position:
        """First plane of the stack, depending on sweep direction."""
        if self.spec.z_direction == AxialDirection.POSITIVE:
            return self.spec.z_range.min
        else:
            return self.spec.z_range.max

    @property
    def z_undershoot(self) -> units.Position:
        """
        Pre-position on the far side of the first plane so the move into
        _z_start takes up backlash. Undershoot direction follows the sweep:
        approach a +z stack from below, a -z stack from above.
        """
        return units.Position(self._z_start - self.spec.z_direction.sign * self._z_axis.backlash)

    def _depth_position(self, k: int) -> units.Position:
        """Target position of plane k (0-indexed), signed by sweep direction."""
        return units.Position(
            self._z_start + self.spec.z_direction.sign * k * self.spec.depth_spacing
        )

    def _work(self):
        try:
            # Move to first plane (takes up backlash from the undershoot side)
            print("Moving to", self._z_start, "(start)")
            self._z_axis.move_to(self._z_start)
            self._frame_acquisition.start()
            self._discard(2 * self.spec.discarded_frames_per_step)

            for k in range(self.n_depths):
                for _ in range(self.spec.published_frames_per_step):
                    with self._receive_product() as product:
                        self._publish(product)

                if k < self.n_depths - 1:
                    # Move to next depth, then wait out sacrificial frames
                    print("Moving to", self._depth_position(k + 1))
                    self._z_axis.move_to(self._depth_position(k + 1))
                    self._discard(self.spec.discarded_frames_per_step)

        finally:
            self._frame_acquisition.stop()
            self._publish(None)  # publish the sentinel

            # restore original velocity & position
            self._z_axis.max_velocity = self._original_z_velocity
            self._z_axis.move_to(self._original_z_position)


class ContinuousStackAcquisition(StackAcquisition):
    """
    Acquire one or more constant-velocity Z stacks.

    Frames are published in volume-major order. Between volumes, frames
    acquired during flyback and backlash take-up are discarded.
    """
    Spec: type[ContinuousStackSpec] = ContinuousStackSpec

    def __init__(self, hw, system_config, spec):
        super().__init__(hw, system_config, spec)
        self.spec: ContinuousStackSpec  # refine type hints

    @classmethod
    def get_specification(cls, spec_name="default") -> ContinuousStackSpec:
        return super().get_specification(spec_name)  # type: ignore

    @property
    def _sweep_sign(self) -> int:
        return self.spec.z_direction.sign

    @property
    def _z_lead_in(self) -> units.Position:
        """
        Point at which the sweep begins.

        The distance between this point and _z_start allows the stage to
        accelerate before entering the published Z range.
        """
        return units.Position(
            self._z_start 
            - self._sweep_sign * self.spec.lead_in_depths * self.spec.depth_spacing
        )

    @property
    def _z_start(self) -> units.Position:
        """First nominal plane of each volume."""
        if self.spec.z_direction == AxialDirection.POSITIVE:
            return self.spec.z_range.min
        return self.spec.z_range.max

    @property
    def _sweep_target(self) -> units.Position:
        """
        Target beyond the last nominal plane.

        The extra travel prevents the stage from decelerating while frames
        inside the requested Z range are being acquired.
        """
        extra_travel = (self.n_depths + self.spec.lead_in_depths) * self.spec.depth_spacing
        return units.Position(self._z_start + self._sweep_sign * extra_travel)

    def _has_entered_stack(self, z: units.Position) -> bool:
        """
        Return True once the frame position is within half a plane of the
        first nominal stack position.
        """
        half_spacing = 0.5 * self.spec.depth_spacing

        if self._sweep_sign > 0:
            return z >= self._z_start - half_spacing

        return z <= self._z_start + half_spacing

    def _prepare_next_volume(self) -> None:
        """
        Fly-back to lead-in point from the correct direction.

        Frames generated during the move are discarded.
        """
        self._z_axis.move_to(self._z_lead_in, blocking=False)

        while True:
            with self._receive_product() as product:
                z = product.positions[-1]

                if abs(z - self._z_lead_in) < self.spec.depth_spacing/10:
                    return

    def _acquire_one_volume(self, volume_index: int, first_sequence_index: int,) -> int:
        """
        Perform one sweep and publish exactly n_depths frames.
        """
        self._z_axis.move_to(self._sweep_target, blocking=False)

        entered_stack = False
        depth_index = 0
        sequence_index = first_sequence_index

        while depth_index < self.n_depths:
            with self._receive_product() as product:
                if not entered_stack:
                    z = product.positions[-1]
                    entered_stack = self._has_entered_stack(z)

                    if not entered_stack:
                        continue

                product.sequence_index = sequence_index
                product.volume_index = volume_index
                product.depth_index = depth_index

                self._publish(product)

                sequence_index += 1
                depth_index += 1

        return sequence_index

    def _work(self):
        frame_rate = self._frame_acquisition.buffer_rate
        sweep_velocity = self.spec.depth_spacing * frame_rate
        sweep_acceleration = sweep_velocity * frame_rate

        sequence_index = 0

        try:
            self._z_axis.move_to(self._z_lead_in, blocking=True)

            self._z_axis.max_velocity = sweep_velocity
            self._z_axis.acceleration = sweep_acceleration

            self._frame_acquisition.start() 
            
            while not self._frame_acquisition.active.is_set(): # wait until FrameAcquisition is active
                time.sleep(0.001)

            for volume_index in range(self.spec.n_volumes):
                if volume_index > 0:
                    self._prepare_next_volume()

                sequence_index = self._acquire_one_volume(
                    volume_index=volume_index,
                    first_sequence_index=sequence_index,
                )
                        
        finally:
            self._frame_acquisition.stop()
            self._publish(None) # publish the sentinel

            # restore original velocity & position
            self._z_axis.max_velocity = self._original_z_velocity
            self._z_axis.acceleration = self._original_z_acceleration
            self._z_axis.move_to(self._original_z_position)
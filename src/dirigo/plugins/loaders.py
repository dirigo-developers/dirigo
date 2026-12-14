import struct
from pathlib import Path

import numpy as np
import tifffile

from dirigo.plugins.acquisitions import FrameAcquisitionSpec, LineCameraAcquisitionSpec
from dirigo.plugins.writers import (
    read_acquisition_spec,
    read_depth_indices,
    read_digitizer_profile,
    read_dirigo_version,
    read_positions,
    read_runtime_info,
    read_sequence_indices,
    read_strip_indices,
    read_system_config,
    read_timestamps,
    read_volume_indices,
)
from dirigo.sw_interfaces.acquisition import Loader


def deserialize_float64_list(blob: bytes):
    """
    Reverse of `serialize_float64_list` (full shape in header).
    Returns a list of np.ndarray, all copies (writable).
    """
    ndims, = struct.unpack_from("<Q", blob, 0)

    fmt          = f"<Q{ndims}Q"
    header_size  = struct.calcsize(fmt)
    shape        = struct.unpack_from(fmt, blob, 0)[1:]

    items_per_frame = np.prod(shape)
    bytes_per_frame = items_per_frame * 8
    n_frames        = (len(blob) - header_size) // bytes_per_frame

    data   = np.frombuffer(blob, dtype=np.float64, offset=header_size)
    stack  = data.reshape((n_frames, *shape))
    return [stack[i].copy() for i in range(n_frames)]


class RawRasterFrameLoader(Loader):   
    def __init__(
        self, 
        file_path: str | Path, 
        strips: int | list[int] | None = None,
        depths: int | list[int] | None = None,
        spec_class: type[FrameAcquisitionSpec] = FrameAcquisitionSpec
    ):
        super().__init__(file_path, thread_name="Raster Frame loader")

        with tifffile.TiffFile(self._file_path) as tif:   
            page = tif.pages[0]
            self._init_product_pool(n=4, shape=page.shape, dtype=page.dtype)

        self.system_config = read_system_config(self._file_path)
        self.spec = spec_class(**read_acquisition_spec(self._file_path))
        self.runtime_info = read_runtime_info(self._file_path)
        self.digitizer_profile = read_digitizer_profile(self._file_path)

        self._timestamps = read_timestamps(self._file_path)
        self._positions = read_positions(self._file_path)
        self._sequence_indices = read_sequence_indices(self._file_path)
        self._strip_indices = read_strip_indices(self._file_path)
        self._depth_indices = read_depth_indices(self._file_path)
        self._volume_indices = read_volume_indices(self._file_path)

        self._dirigo_version = read_dirigo_version(self._file_path)

        if strips is None:
            self._selected_strips = list(set(self._strip_indices))
        elif isinstance(strips, list):
            self._selected_strips = strips
        elif isinstance(strips, int):
            self._selected_strips = [strips]
        else:
            raise ValueError("strips must be an integer or list of integers (or None)")

        if depths is None:
            self._selected_depths = list(set(self._depth_indices))
        elif isinstance(depths, list):
            self._selected_depths = depths
        elif isinstance(depths, int):
            self._selected_depths = [depths]
        else:
            raise ValueError("depths must be an integer or list of integers (or None)")
        
        self.frames_read = 0

    def _work(self):
        try:
            with tifffile.TiffFile(self._file_path) as tif:   
                
                while self.frames_read < len(tif.pages):
                    chosen_strip = self._strip_indices[self.frames_read] in self._selected_strips
                    chosen_depth = self._depth_indices[self.frames_read] in self._selected_depths
                    if not (chosen_strip and chosen_depth):
                        self.frames_read += 1
                        continue
                        
                    frame = self._get_free_product()

                    # Copy raw data
                    frame.data[...] = tif.pages[self.frames_read].asarray()

                    # Copy metadata, if available
                    if self._timestamps:
                        frame.timestamps = self._timestamps[self.frames_read]
                    if self._positions:
                        frame.positions = self._positions[self.frames_read]
                    if self._sequence_indices:
                        frame.sequence_index = self._sequence_indices[self.frames_read]
                    if self._strip_indices:
                        frame.strip_index = self._strip_indices[self.frames_read]
                    if self._depth_indices:
                        frame.depth_index = self._depth_indices[self.frames_read]
                    if self._volume_indices:
                        frame.volume_index = self._volume_indices[self.frames_read]

                    print(f"publishing frame {self.frames_read}")
                    self._publish(frame)

                    self.frames_read += 1
        finally:
            self._publish(None) # sentinel coding finished


class RawCameraFrameLoader(Loader):
    def __init__(
        self, 
        file_path: str | Path, 
        spec_class: type[LineCameraAcquisitionSpec] = LineCameraAcquisitionSpec
    ):
        super().__init__(file_path, thread_name="Camera Frame loader")

        self.system_config = read_system_config(self._file_path)
        self.spec = spec_class(**read_acquisition_spec(self._file_path))
        self.runtime_info = read_runtime_info(self._file_path)
        # self.camera_profile = read_camera_profile(self._file_path)

        self._timestamps = None
        self._positions = read_positions(self._file_path)
        self._sequence_indices = read_sequence_indices(self._file_path)
        self._strip_indices = read_strip_indices(self._file_path)
        self._depth_indices = read_depth_indices(self._file_path)
        self._volume_indices = read_volume_indices(self._file_path)
        
        self._dirigo_version = read_dirigo_version(self._file_path)

        with tifffile.TiffFile(self._file_path) as tif:   
            page = tif.pages[0]
            Ny = self.spec.lines_per_buffer
            Nx = self.spec.pixels_per_line
            Nc = page.shape[-1]
            self._init_product_pool(n=4, shape=(Ny,Nx,Nc), dtype=page.dtype)

        self.frames_read = 0

    def _work(self):
        try:
            with tifffile.TiffFile(self._file_path) as tif:

                if len(tif.pages[0].shape) == 2:
                    # In case files saved in non-contig mode
                    n_buffers = len(tif.pages) // self.spec.lines_per_buffer
                elif len(tif.pages[0].shape) == 3:
                    n_buffers = len(tif.pages)

                while self.frames_read < n_buffers:
                    frame = self._get_free_product()

                    # Copy raw data
                    if len(tif.pages[0].shape) == 2:
                        Ny = frame.data.shape[0]
                        for i in range(Ny):
                            frame.data[i,...] = tif.pages[Ny*self.frames_read + i].asarray()
                    elif len(tif.pages[0].shape) == 3:
                        frame.data[...] = tif.pages[self.frames_read].asarray()

                    # Copy metadata, if available
                    if self._timestamps:
                        frame.timestamps = self._timestamps[self.frames_read]
                    if self._positions:
                        frame.positions = self._positions[self.frames_read]
                    if self._sequence_indices:
                        frame.sequence_index = self._sequence_indices[self.frames_read]
                    if self._strip_indices:
                        frame.strip_index = self._strip_indices[self.frames_read]
                    if self._depth_indices:
                        frame.depth_index = self._depth_indices[self.frames_read]
                    if self._volume_indices:
                        frame.volume_index = self._volume_indices[self.frames_read]

                    print(f"publishing frame {self.frames_read}")
                    self._publish(frame)

                    self.frames_read += 1
        finally:
            self._publish(None) # sentinel coding finished
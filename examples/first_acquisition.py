"""Acquire three reconstructed raster frames and save them in one TIFF."""

from uuid import uuid4

import tifffile

from dirigo.main import Dirigo
from dirigo.plugins.acquisitions import FrameAcquisition


def main() -> None:
    spec = FrameAcquisition.get_specification("first-image")

    diri = Dirigo()
    try:
        acquisition = diri.make_acquisition(
            name="raster_frame", 
            spec=spec,
        )
        processor = diri.make_processor(
            name="raster_frame", 
            upstream=acquisition,
        )
        writer = diri.make_writer(
            name="tiff",
            upstream=processor,
            basename=f"first-image-{uuid4().hex}",
            max_frames_per_file=100,
        )

        diri.start()

    except (Exception, KeyboardInterrupt) as error:
        diri.stop()
        diri.wait(timeout=5)

    path = writer.last_saved_file_path
    frame_count = spec.frames_per_acquisition
    if writer.frames_saved != frame_count or path is None:
        raise RuntimeError(f"Expected {frame_count} frames, saved {writer.frames_saved}.")

    frames = tifffile.imread(path)
    print(f"Saved {writer.frames_saved} frames to {path}")
    print(f"TIFF array shape: {frames.shape}")


if __name__ == "__main__":
    main()

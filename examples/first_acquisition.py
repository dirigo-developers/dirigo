"""Acquire three reconstructed raster frames and save them in one TIFF."""

from datetime import datetime

import tifffile

from dirigo.main import Dirigo


def main() -> None:
    diri = Dirigo()

    acquisition = diri.make_acquisition(
        name="raster_frame", 
        spec="first_acquisition_spec",
    )
    processor = diri.make_processor(
        name="raster_frame", 
        upstream=acquisition,
    )
    writer = diri.make_writer(
        name="tiff",
        upstream=processor,
        basename=f"first_image_{datetime.now().strftime("%Y-%m-%dT%H-%M-%S")}",
        max_frames_per_file=100,
    )

    try:
        diri.start()
        diri.join(timeout=30)

    except (Exception, KeyboardInterrupt):
        diri.stop()
        raise

    # Check saved data
    path = writer.last_saved_file_path
    frames = tifffile.imread(path)
    print(f"Saved {writer.frames_saved} frames to {path}")
    print(f"TIFF array shape (T, Y, X, C): {frames.shape}")


if __name__ == "__main__":
    main()

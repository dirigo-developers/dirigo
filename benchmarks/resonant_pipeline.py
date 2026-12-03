"""Measure paced frame reconstruction and display rendering together."""

import argparse
from contextlib import closing
from time import monotonic, perf_counter_ns

import numpy as np
from numba import get_num_threads, set_num_threads, threading_layer

from dirigo import units
from dirigo.display import (
    ChannelSettings,
    ColorVector,
    Display,
    DisplaySettings,
    Linear,
)
from dirigo.frames import FrameArray
from dirigo.hardware.capture import CaptureInfo, CaptureLayout, SampleArray
from dirigo.pipeline.exceptions import EndOfStream
from dirigo.pipeline.pipeline import Pipeline
from dirigo.pipeline.product import Metadata, Product
from dirigo.pipeline.sink import Sink
from dirigo.processors.display import DisplayProcessor
from dirigo.processors.frame import FrameProcessor
from dirigo.records import RecordBatch
from dirigo.resonant_raster import ResonantRasterPlan
from dirigo.sources.raster_frame_acquisition import RasterFrameAcquisition
from dirigo.system import System

from ._tiff_config import due_slot
from .resonant_reconstruction import _plan_frame, _positive_int


class _PacedCapture(RasterFrameAcquisition):
    """Publish synthetic two-channel raw batches at the planned frame rate."""

    def __init__(
        self, plan: ResonantRasterPlan, *, system: System, frames: int
    ) -> None:
        super().__init__(plan.geometry.spec, system=system)
        self._plan = plan
        self._frames = frames
        self._template: SampleArray | None = None
        self.fps = float(plan.nominal_frame_rate)
        self.started_at = 0.0
        self.expired_slots = 0
        self.queue_drops = 0
        self.copy_times_ns: list[int] = []

    def _prepare(self) -> None:
        plan = self._plan
        assert plan is not None
        layout = CaptureLayout(
            shape=(plan.records_per_batch, plan.record_length, 2),
            channel_indices=(0, 1),
            dtype=np.dtype(np.uint16),
        )
        self._template = np.random.default_rng(0).integers(
            0, 4096, size=layout.shape, dtype=np.uint16
        )
        self._capture_layout = layout
        self._sample_code_range = units.IntRange(0, 4095)
        self._prepared = True

    def _work(self) -> None:
        layout = self.capture_layout
        records_per_frame = self.plan.records_per_frame
        template = self._template
        assert template is not None

        info = CaptureInfo()
        self.started_at = monotonic()
        index = 0
        while index < self._frames:
            due = self.started_at + index / self.fps
            if self._abort_requested.wait(max(0.0, due - monotonic())):
                return

            index, skipped = due_slot(
                index, monotonic() - self.started_at, self.fps, self._frames
            )
            self.expired_slots += skipped
            if index == self._frames:
                return

            copy_started_ns = perf_counter_ns()
            samples = template.copy()
            self.copy_times_ns.append(perf_counter_ns() - copy_started_ns)
            samples.setflags(write=False)

            batch = RecordBatch(
                samples=samples,
                layout=layout,
                info=info,
                first_record=index * records_per_frame,
                records_per_frame=records_per_frame,
            )
            try:
                self._publish(
                    Product(batch, metadata=Metadata(sequence_index=index)), timeout=0
                )
            except TimeoutError:
                self.queue_drops += 1
            index += 1


class _ThreadedFrameProcessor(FrameProcessor):
    """Apply a Numba thread budget on the reconstruction worker thread."""

    def __init__(self, upstream: RasterFrameAcquisition, *, threads: int) -> None:
        super().__init__(upstream=upstream)
        self._threads = threads

    def _work(self) -> None:
        set_num_threads(self._threads)
        super()._work()


class _ThreadedDisplayProcessor(DisplayProcessor):
    """Apply a Numba thread budget on the display worker thread."""

    def __init__(
        self, upstream: FrameProcessor, *, display: Display, threads: int
    ) -> None:
        super().__init__(upstream=upstream, display=display)
        self._threads = threads

    def _work(self) -> None:
        set_num_threads(self._threads)
        super()._work()


class _RenderProbe(Sink[FrameArray]):
    """Timestamp each rendered output as it leaves the display worker."""

    def __init__(self, upstream: DisplayProcessor) -> None:
        super().__init__(upstream=upstream)
        self.arrivals: list[tuple[int, float]] = []

    def _prepare(self) -> None:
        pass

    def _work(self) -> None:
        try:
            while True:
                with self._receive() as product:
                    arrived_at = monotonic()
                    index = product.metadata.sequence_index
                    if index is None:
                        raise RuntimeError("Rendered output has no sequence index.")
                    self.arrivals.append((index, arrived_at))
        except EndOfStream:
            return

    def _close(self) -> None:
        pass


def main() -> None:
    """Run the paced two-channel benchmark and report render deadlines."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=_positive_int, default=1024)
    parser.add_argument("--height", type=_positive_int, default=1024)
    parser.add_argument("--sample-rate", type=units.SampleRate, default="100 MS/s")
    parser.add_argument("--frequency", type=units.Frequency, default="8 kHz")
    parser.add_argument("--frames", type=_positive_int, default=300)
    parser.add_argument("--reconstruction-threads", type=_positive_int, default=4)
    parser.add_argument("--display-threads", type=_positive_int, default=2)
    args = parser.parse_args()

    max_threads = get_num_threads()
    if max(args.reconstruction_threads, args.display_threads) > max_threads:
        parser.error(f"Thread counts must be at most {max_threads}.")

    layer = threading_layer()
    if layer == "workqueue":
        parser.error("The paced benchmark requires the omp or tbb threading layer.")

    try:
        plan = _plan_frame(
            width=args.width,
            height=args.height,
            sample_rate=args.sample_rate,
            frequency=args.frequency,
        )
    except ValueError as exc:
        parser.error(str(exc))

    limits = units.IntRange(-32768, 32767)
    settings = DisplaySettings(
        channels=(
            ChannelSettings(limits=limits, color=ColorVector((0.0, 1.0, 0.0))),
            ChannelSettings(limits=limits, color=ColorVector((1.0, 0.0, 1.0))),
        ),
        transfer_function=Linear(),
    )

    with closing(System({})) as system:
        source = _PacedCapture(plan, system=system, frames=args.frames)
        frames = _ThreadedFrameProcessor(source, threads=args.reconstruction_threads)
        display = _ThreadedDisplayProcessor(
            frames, display=Display(settings=settings), threads=args.display_threads
        )
        probe = _RenderProbe(display)
        pipeline = Pipeline(probe)

        began_at = monotonic()
        pipeline.start()
        launch_ms = 1000 * (monotonic() - began_at)
        try:
            pipeline.wait()
        except KeyboardInterrupt:
            pipeline.abort()
            pipeline.wait()
            raise

    frame_period_ms = 1000 / source.fps
    print(
        f"{plan.geometry.columns} x {plan.geometry.rows}, 2 channels, "
        f"{source.fps:.2f} frames/s ({frame_period_ms:.2f} ms per frame)"
    )
    print(
        f"Numba {layer}, reconstruction {args.reconstruction_threads} threads, "
        f"display {args.display_threads} threads"
    )
    print(f"Pipeline.start() {launch_ms:.2f} ms")
    print(f"Rendered {len(probe.arrivals)} of {args.frames} scheduled frames")
    print(
        f"Expired source slots {source.expired_slots}, "
        f"raw queue drops {source.queue_drops}"
    )

    if source.copy_times_ns:
        copy_ms = np.asarray(source.copy_times_ns, dtype=np.float64) / 1e6
        median_copy_ms = float(np.median(copy_ms))
        p95_copy_ms = float(np.percentile(copy_ms, 95))
        print(
            f"Raw allocation and copy ({copy_ms.size} attempts), "
            f"median {median_copy_ms:.2f} ms, p95 {p95_copy_ms:.2f} ms"
        )

    if probe.arrivals:
        first_index, first_at = probe.arrivals[0]
        first_ms = 1000 * (first_at - began_at)
        print(f"First render (slot {first_index}) {first_ms:.2f} ms from start")
        latency_ms = 1000 * np.asarray(
            [
                at - (source.started_at + index / source.fps)
                for index, at in probe.arrivals
            ]
        )
        missed_deadlines = int(np.count_nonzero(latency_ms >= frame_period_ms))
        print(f"Rendered frames reaching or passing their deadline {missed_deadlines}")
        if latency_ms.size > 1:
            later_ms = latency_ms[1:]
            median_ms = float(np.median(later_ms))
            p95_ms = float(np.percentile(later_ms, 95))
            print(f"Later renders, median {median_ms:.2f} ms, p95 {p95_ms:.2f} ms")


if __name__ == "__main__":
    main()

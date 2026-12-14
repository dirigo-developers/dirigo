import nidaqmx
from nidaqmx.constants import LineGrouping

from dirigo.hw_interfaces.illuminator import Illuminator
from dirigo.plugins.scanners import validate_ni_channel


class LEDViaNI(Illuminator):
    def __init__(
        self, 
        enable_channel: str, 
        initial_state: bool = False,
        active_low: bool = False,
        **kwargs,
    ):
        super().__init__()
        validate_ni_channel(enable_channel)

        self._enable_channel = enable_channel
        self._on_level = not active_low
        
        self._write_state(initial_state)

    def _write_state(self, is_on: bool):
        level = self._on_level if is_on else not self._on_level

        with nidaqmx.Task("Line illumination") as task:
            task.do_channels.add_do_chan(
                lines=self._enable_channel,
                line_grouping=LineGrouping.CHAN_PER_LINE,
            )
            task.write(level)

    def turn_on(self):
        self._write_state(True)

    def turn_off(self):
        self._write_state(False)

    def close(self):
        pass

    @property
    def intensity(self):
        raise NotImplementedError("LED can only be controlled digitally (ON/OFF)")

    @intensity.setter
    def intensity(self, new_value):
        raise NotImplementedError("LED can only be controlled digitally (ON/OFF)")

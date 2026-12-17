from abc import abstractmethod

from dirigo import units
from dirigo.hw_interfaces.hw_interface import HardwareInterface


class Laser(HardwareInterface):
    """
    Dirigo laser interface
    """
    attr_name = "laser"

    def __init__(self):
        pass

    @property
    @abstractmethod
    def wavelength(self) -> units.Position:
        pass

    @abstractmethod
    def turn_on(self):
        pass

    @abstractmethod
    def turn_off(self):
        pass


class TunableLaser(Laser):
    """
    Dirigo interface for a wavelength-tunable Laser.
    """

    @abstractmethod
    def tune_wavelength(self, new_wavelength: units.Position) -> None:
        """Adjust laser center wavelength"""

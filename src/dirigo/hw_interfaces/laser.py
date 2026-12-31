from abc import abstractmethod

from dirigo.quantity import Length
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
    def wavelength(self) -> Length:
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
    def tune_wavelength(self, new_wavelength: Length) -> None:
        """Adjust laser center wavelength"""

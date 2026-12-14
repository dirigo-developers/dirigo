from abc import abstractmethod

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
    def wavelength(self):
        pass

    @abstractmethod
    def turn_on(self):
        pass

    @abstractmethod
    def turn_off(self):
        pass

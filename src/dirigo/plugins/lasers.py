from dirigo.hw_interfaces.laser import Laser
from dirigo.quantity import Length


class GenericLaser(Laser):
    def __init__(
        self,
        model: str,
        wavelength: str | Length,
        **kwargs,
    ):
        self._model = model
        self._wavelength = Length(wavelength)

    @property
    def wavelength(self) -> Length:
        return self._wavelength

    def turn_on(self):
        raise NotImplementedError("Cannot turn GenericLaser on or off")

    def turn_off(self):
        raise NotImplementedError("Cannot turn GenericLaser on or off")

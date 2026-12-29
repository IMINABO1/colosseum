class GPIOZeroError(Exception):
    pass


class DeviceClosed(GPIOZeroError):
    pass


class BadPinFactory(GPIOZeroError, ImportError):
    pass


class GPIODeviceError(GPIOZeroError):
    pass


class GPIOPinMissing(GPIODeviceError, ValueError):
    pass


class GPIOPinInUse(GPIODeviceError):
    pass


class PinInvalidPin(GPIOZeroError, ValueError):
    pass


class OutputDeviceError(GPIODeviceError):
    pass


class OutputDeviceBadValue(OutputDeviceError, ValueError):
    pass


class DeviceWarning(UserWarning):
    pass


class DistanceSensorNoEcho(DeviceWarning):
    pass

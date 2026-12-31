"""Picamera2: the pictures of the camera that the design gives this board, as many and as large as that camera takes."""
import atlas_sim as sim

sim.only_on(False, "picamera2")

import numpy as np  # noqa: E402

__getattr__ = sim.missing("picamera2")
_ORDER = {"RGB888": (2, 1, 0), "BGR888": (0, 1, 2), "XRGB8888": (2, 1, 0, 3), "XBGR8888": (0, 1, 2, 3)}        # these names say it backwards, in the real library too


class _Stream:
    def __init__(self, size=None, format=None):  # noqa: A002
        self.size, self.format = size, format

    def align(self, optimal=True):
        pass


class _Settings:
    """A configuration that can also be filled in piece by piece, as in picam2.preview_configuration.main.size = ..."""

    def __init__(self, size, format):  # noqa: A002
        self.main, self.lores, self.raw, self.controls = _Stream(size, format), None, None, _Controls()

    def align(self, optimal=True):
        pass

    def enable_lores(self, on=True):
        self.lores = _Stream(self.main.size, "RGB888") if on else None

    def plain(self):
        return {"main": vars(self.main), "lores": self.lores and vars(self.lores), "controls": dict(vars(self.controls))}


class _Controls:
    def __init__(self, camera=None):
        self.__dict__["_camera"] = camera

    def __setattr__(self, name, value):
        self.__dict__[name] = value
        if self._camera is not None:
            self._camera.set_controls({name: value})


class CameraConfiguration(dict):
    pass


class Picamera2:
    WARNING, ERROR, INFO, DEBUG = 30, 40, 20, 10

    @staticmethod
    def global_camera_info():
        return [{"Model": "atlas", "Location": 2, "Rotation": 0, "Id": f"/base/atlas/camera{n}", "Num": int(n)} for n in sorted(sim.FACTS["cameras"], key=int)]

    @staticmethod
    def set_logging(level=None, output=None, msg=None):
        pass

    def __init__(self, camera_num=0, verbose_console=None, tuning=None, allocator=None):
        if (spec := sim.camera(camera_num)) is None:
            raise IndexError("list index out of range")
        self._n, self._spec, self._last, self.started, self.is_open = camera_num, spec, None, False, True
        self._hz = spec["fps"]
        self.sensor_resolution = tuple(spec["size"])
        self.camera_properties = {"Model": "atlas", "PixelArraySize": self.sensor_resolution, "Rotation": 0, "Location": 2}
        self.controls = _Controls(self)
        self.preview_configuration, self.still_configuration, self.video_configuration = (_Settings(*x) for x in (((640, 480), "XBGR8888"), (self.sensor_resolution, "BGR888"), ((1280, 720), "XBGR8888")))
        self.camera_config = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def _made(self, main, lores, controls, size, format, more):  # noqa: A002
        whole = lambda x, size, format: {"size": tuple((x or {}).get("size") or size), "format": (x or {}).get("format") or format}  # noqa: A002
        main = whole(main, size, format)
        return CameraConfiguration(main=main, lores=whole(lores, main["size"], "RGB888") if lores is not None else None, controls=dict(controls or {}), transform=more.get("transform"))

    def create_preview_configuration(self, main=None, lores=None, raw=None, controls=None, **more):
        return self._made(main, lores, controls, (640, 480), "XBGR8888", more)

    def create_still_configuration(self, main=None, lores=None, raw=None, controls=None, **more):
        return self._made(main, lores, controls, self.sensor_resolution, "BGR888", more)

    def create_video_configuration(self, main=None, lores=None, raw=None, controls=None, **more):
        return self._made(main, lores, controls, (1280, 720), "XBGR8888", more)

    def configure(self, camera_config="preview"):
        if self.started:
            raise RuntimeError("Camera must be stopped before configuring")
        if camera_config is None:
            camera_config = "preview"
        if isinstance(camera_config, str):
            camera_config = getattr(self, f"{camera_config}_configuration")
        if isinstance(camera_config, _Settings):
            camera_config = self._made(*(camera_config.plain()[k] for k in ("main", "lores", "controls")), (640, 480), "XBGR8888", {})
        for name in ("main", "lores"):
            if (stream := camera_config.get(name)) and stream["format"] not in _ORDER:
                sim.lacks(f"the picture format {stream['format']}", f"Use one of {', '.join(_ORDER)}")
                raise RuntimeError(f"Colosseum's camera has no picture format {stream['format']}")
        self.camera_config = camera_config
        self.set_controls(camera_config.get("controls") or {})

    def set_controls(self, controls):
        if "FrameRate" in controls:
            self._hz = min(float(controls["FrameRate"]), self._spec["fps"])
        if "FrameDurationLimits" in controls:
            self._hz = min(1e6 / max(controls["FrameDurationLimits"][0], 1), self._spec["fps"])

    def start_preview(self, preview=None, **_):
        pass

    def stop_preview(self):
        pass

    def start(self, config=None, show_preview=False, event=None):
        if self.camera_config is None or config is not None:
            self.configure(config)
        self.started = True

    def stop(self):
        self.started = False

    def close(self):
        self.started = self.is_open = False

    def _shot(self, name="main"):
        if not self.started:
            raise RuntimeError("Camera is not started")
        stream = self.camera_config.get(name)
        if not stream:
            raise RuntimeError(f"Stream {name!r} is not defined")
        rgb, self._last = sim.shot(self._n, stream["size"], self._hz, self._last)
        flip = self.camera_config.get("transform")
        if flip is not None:
            rgb = rgb[::-1 if getattr(flip, "vflip", 0) else 1, ::-1 if getattr(flip, "hflip", 0) else 1]
        return rgb, stream["format"]

    def capture_array(self, name="main", wait=None, signal_function=None):
        rgb, kind = self._shot(name)
        order = _ORDER[kind]
        if len(order) == 4:
            rgb = np.concatenate([rgb, np.full((*rgb.shape[:2], 1), 255, np.uint8)], 2)
        return np.ascontiguousarray(rgb[:, :, order])

    def capture_image(self, name="main", wait=None, signal_function=None):
        from PIL import Image
        return Image.fromarray(np.ascontiguousarray(self._shot(name)[0]))

    def capture_file(self, file_output, name="main", format=None, wait=None, signal_function=None):  # noqa: A002
        data = sim.encoded(self._shot(name)[0], _kind(file_output, format))
        if hasattr(file_output, "write"):
            file_output.write(data)
        else:
            with open(file_output, "wb") as f:
                f.write(data)
        return self.capture_metadata()

    def capture_metadata(self, wait=None):
        if self._last is None:
            self._shot()
        return {"SensorTimestamp": int(self._last * 1e9), "FrameDuration": int(1e6 / self._hz)}

    def start_and_capture_file(self, name="image.jpg", delay=1, preview_mode="preview", capture_mode="still", show_preview=True, exif_data=None):
        """The camera runs for a while before the picture, to get used to the light."""
        self.start()
        sim.sleep(delay or 0)
        self.stop()
        self.start(capture_mode)
        self.capture_file(name)
        self.stop()

    def switch_mode_and_capture_array(self, camera_config, name="main"):
        return self._switched(camera_config, lambda: self.capture_array(name))

    def switch_mode_and_capture_file(self, camera_config, file_output, name="main", format=None):  # noqa: A002
        return self._switched(camera_config, lambda: self.capture_file(file_output, name, format))

    def _switched(self, config, take):
        was = self.camera_config
        self.stop()
        self.start(config)
        got = take()
        self.stop()
        self.start(was)
        return got

    def __getattr__(self, name):
        return sim.missing("Picamera2")(name)


class Preview:
    NULL, DRM, QT, QTGL = 0, 1, 2, 3


def _kind(file_output, format):  # noqa: A002
    kind = (format or getattr(file_output, "name", None) or str(file_output)).rpartition(".")[2].lower()
    return "png" if kind == "png" else "jpg"

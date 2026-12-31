"""The camera, as OpenCV gives it: VideoCapture, whether the rest of cv2 is the real one or Colosseum's few functions."""
import re

import atlas_sim as sim
import numpy as np

WIDTH, HEIGHT, FPS, POS_MSEC = 3, 4, 5, 0


class VideoCapture:
    def __init__(self, index=None, apiPreference=0, params=None):  # noqa: N803
        self._n = self._spec = self._last = self._got = None
        if index is not None:
            self.open(index, apiPreference)

    def open(self, index, apiPreference=0, params=None):  # noqa: N803
        text, size, hz = str(index), None, None
        if "!" in text:                                # a GStreamer pipeline, which is how a Jetson reads the camera on its ribbon cable
            m = re.search(r"sensor[-_]id\s*=\s*(\d+)", text) or re.search(r"/dev/video(\d+)", text)
            n = int(m[1]) if m else 0
            size = [int(x[-1]) for k in ("width", "height") if (x := re.findall(rf"\b{k}\s*=\s*(?:\(int\)\s*)?(\d+)", text))]
            hz = re.search(r"framerate\s*=\s*(?:\(fraction\)\s*)?(\d+)/(\d+)", text)
        elif m := re.fullmatch(r"(?:/dev/video)?(\d+)", text):
            n = int(m[1])
            if not sim.FACTS["jetson"]:
                sim.remark("cv2.VideoCapture only finds a USB camera on a real Raspberry Pi 5. One on the ribbon cable needs picamera2")
        else:
            sim.lacks("video files and streams in cv2.VideoCapture")
            return False
        self._spec = sim.camera(n)
        if self._spec is None:
            return False
        self._n, self._size, self._hz = n, list(size) if size and len(size) == 2 else self._usual(), self._spec["fps"]
        if hz:
            self._hz = min(self._hz, int(hz[1]) / int(hz[2]))
        return True

    def _usual(self):
        """Most cameras begin with 640 x 480."""
        w, h = self._spec["size"]
        return [640, 480] if w >= 640 and h >= 480 else [w, h]

    def isOpened(self):  # noqa: N802
        return self._spec is not None

    def release(self):
        self._spec = None

    def grab(self):
        if self._spec is None:
            return False
        self._got, self._last = sim.shot(self._n, self._size, self._hz, self._last)
        return True

    def retrieve(self, image=None, flag=0):
        if self._got is None:
            return False, None
        return True, np.ascontiguousarray(self._got[:, :, ::-1])

    def read(self, image=None):
        return self.retrieve() if self.grab() else (False, None)

    def get(self, prop):
        if self._spec is None:
            return 0.0
        return float({WIDTH: self._size[0], HEIGHT: self._size[1], FPS: self._hz, POS_MSEC: (self._last or 0) * 1000}.get(prop, 0))

    def set(self, prop, value):
        if self._spec is None:
            return False
        if prop == FPS:
            self._hz = min(max(float(value), .1), self._spec["fps"])
        elif prop in (WIDTH, HEIGHT):
            self._size[prop - WIDTH] = max(1, min(int(value), self._spec["size"][prop - WIDTH]))
        return prop in (FPS, WIDTH, HEIGHT)

    def getBackendName(self):  # noqa: N802
        return "V4L2"


def imshow(*_):
    """There is no screen on the board."""


def wait_key(delay=0):
    if delay <= 0:
        sim.lacks("waiting for a key in an OpenCV window", "Nobody presses one, so the program waits there for good")
        sim.park()
    sim.sleep(delay / 1000)
    return -1


def put_camera_in():
    """Atlas's camera and no windows, in whichever cv2 this Python has."""
    import cv2
    cv2.VideoCapture = VideoCapture
    cv2.waitKey = cv2.waitKeyEx = cv2.pollKey = wait_key
    cv2.imshow = cv2.namedWindow = cv2.moveWindow = cv2.resizeWindow = cv2.destroyWindow = cv2.destroyAllWindows = imshow

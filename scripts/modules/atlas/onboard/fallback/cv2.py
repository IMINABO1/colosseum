"""The little of OpenCV that it takes to get a picture and to send it on, for a computer that doesn't have the real one."""
import atlas_sim as sim
import numpy as np

CAP_PROP_POS_MSEC, CAP_PROP_FRAME_WIDTH, CAP_PROP_FRAME_HEIGHT, CAP_PROP_FPS, CAP_PROP_FOURCC, CAP_PROP_BUFFERSIZE = 0, 3, 4, 5, 6, 38
CAP_ANY, CAP_V4L, CAP_V4L2, CAP_GSTREAMER = 0, 200, 200, 1800
COLOR_BGR2BGRA = COLOR_RGB2RGBA = 0
COLOR_BGRA2BGR = COLOR_RGBA2RGB = 1
COLOR_BGRA2RGB = COLOR_RGBA2BGR = 3
COLOR_BGR2RGB = COLOR_RGB2BGR = 4
COLOR_BGR2GRAY, COLOR_RGB2GRAY = 6, 7
IMWRITE_JPEG_QUALITY, IMWRITE_PNG_COMPRESSION = 1, 16

VideoCapture = waitKey = waitKeyEx = pollKey = imshow = namedWindow = moveWindow = resizeWindow = destroyWindow = destroyAllWindows = None        # atlas_cv puts these in


class error(Exception):
    pass


def VideoWriter_fourcc(*letters):  # noqa: N802
    return sum(ord(c) << 8 * i for i, c in enumerate(letters))


def cvtColor(src, code):  # noqa: N802
    if code == 0:
        return np.concatenate([src, np.full((*src.shape[:2], 1), 255, np.uint8)], 2)
    if code in (1, 3, 4):
        return np.ascontiguousarray(src[:, :, 2::-1] if code != 1 else src[:, :, :3])
    b, g, r = (src[:, :, i].astype(np.uint32) for i in ((0, 1, 2) if code == 6 else (2, 1, 0)))
    return (b * 1868 + g * 9617 + r * 4899 + 8192 >> 14).astype(np.uint8)


def _encoded(ext, img, params):
    quality = dict(zip(params[::2], params[1::2])).get(IMWRITE_JPEG_QUALITY, 95) if params else 95
    img = np.repeat(img[:, :, None], 3, 2) if img.ndim == 2 else img[:, :, 2::-1]
    return sim.encoded(img, "png" if ext.lower().endswith("png") else "jpg", quality)


def imencode(ext, img, params=None):
    return True, np.frombuffer(_encoded(ext, img, params), np.uint8)


def imwrite(filename, img, params=None):
    with open(filename, "wb") as f:
        f.write(_encoded(str(filename), img, params))
    return True

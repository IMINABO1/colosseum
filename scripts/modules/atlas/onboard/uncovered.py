"""What drives hardware or needs Linux in a way that Colosseum has no stand-in for: {module: what it is}."""
UNCOVERED = {**dict.fromkeys(("board", "busio", "digitalio", "pwmio", "analogio", "microcontroller"), "Adafruit Blinka"), **dict.fromkeys(("neopixel", "rpi_ws281x"), "NeoPixel lamps"), **dict.fromkeys(("rclpy", "rospy"), "ROS"),
             **dict.fromkeys(("bluetooth", "bleak"), "Bluetooth"), **dict.fromkeys(("jetson_inference", "jetson_utils", "jetcam"), "NVIDIA's own camera and vision library"),
             "pigpio": "pigpio, which doesn't work on a Raspberry Pi 5 either", "picamera": "the old picamera, which doesn't work on a Raspberry Pi 5 either", "wiringpi": "WiringPi", "gpiod": "libgpiod", "periphery": "python-periphery", "sense_hat": "the Sense HAT"}


def uncovered(module: str) -> str:
    """What a module is for if Atlas can't run it, else nothing."""
    return UNCOVERED.get(module) or ("Adafruit Blinka" if module.startswith("adafruit_") else "")

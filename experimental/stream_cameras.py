#!/usr/bin/env python3
"""
Stream all connected USB (V4L2) cameras over RTSP.

Each detected camera gets its own mount point:
    rtsp://<device-ip>:8554/cam0
    rtsp://<device-ip>:8554/cam1
    ...

Requires:  sudo apt install gir1.2-gst-rtsp-server-1.0

Usage:
    ./stream_cameras.py                         # auto-detect cameras, 1280x720@30
    ./stream_cameras.py --width 1920 --height 1080
    ./stream_cameras.py --devices /dev/video0 /dev/video2
"""
import argparse
import fcntl
import glob
import signal
import socket
import struct
import sys

import gi

gi.require_version("Gst", "1.0")
try:
    gi.require_version("GstRtspServer", "1.0")
except ValueError:
    sys.exit("GstRtspServer not found. Install it with:\n"
             "  sudo apt install gir1.2-gst-rtsp-server-1.0")
from gi.repository import GLib, Gst, GstRtspServer  # noqa: E402

VIDIOC_QUERYCAP = 0x80685600          # _IOR('V', 0, struct v4l2_capability)
V4L2_CAP_VIDEO_CAPTURE = 0x00000001
V4L2_CAP_DEVICE_CAPS = 0x80000000


def is_capture_device(path):
    """True if the node can capture video (filters out UVC metadata nodes)."""
    try:
        with open(path, "rb") as f:
            buf = bytearray(104)
            fcntl.ioctl(f, VIDIOC_QUERYCAP, buf)
    except OSError:
        return False
    caps, device_caps = struct.unpack_from("<II", buf, 84)
    if caps & V4L2_CAP_DEVICE_CAPS:
        caps = device_caps
    return bool(caps & V4L2_CAP_VIDEO_CAPTURE)


def find_cameras():
    nodes = sorted(glob.glob("/dev/video*"), key=lambda p: int(p[10:] or 0))
    return [n for n in nodes if is_capture_device(n)]


def build_pipeline(device, a):
    if a.format == "mjpeg":
        src = (f"v4l2src device={device} do-timestamp=true ! "
               f"image/jpeg,width={a.width},height={a.height},framerate={a.fps}/1 ! "
               f"jpegdec")
    else:
        src = (f"v4l2src device={device} do-timestamp=true ! "
               f"video/x-raw,format=YUY2,width={a.width},height={a.height},"
               f"framerate={a.fps}/1")
    # A small leaky queue: if the encoder or network falls behind, drop the OLDEST frames
    # instead of letting them pile up (a backlog is what shows up as seconds of delay).
    drop = "queue max-size-buffers=2 max-size-bytes=0 max-size-time=0 leaky=downstream"
    if a.encoder == "nvenc":
        # Jetson hardware encoder: keeps the CPU free, so frames are not delayed by load.
        enc = (f"videoconvert ! video/x-raw,format=NV12 ! nvvidconv ! "
               f"video/x-raw(memory:NVMM),format=NV12 ! "
               f"nvv4l2h264enc bitrate={a.bitrate * 1000} preset-level=1 maxperf-enable=1 "
               f"insert-sps-pps=true idrinterval={a.fps} ! ")
    else:
        # vbv-buf-capacity: the default (600 ms) lets the rate control buffer bursts that
        # then arrive late; 100 ms keeps the stream close to real time.
        enc = (f"videoconvert ! video/x-raw,format=I420 ! "
               f"x264enc tune=zerolatency speed-preset=ultrafast bframes=0 "
               f"bitrate={a.bitrate} vbv-buf-capacity=100 key-int-max={a.fps} ! ")
    return (f"( {src} ! {drop} ! {enc}"
            f"h264parse ! rtph264pay name=pay0 pt=96 config-interval=1 )")


def local_ip():
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"


def main():
    p = argparse.ArgumentParser(description="Stream USB cameras over RTSP")
    p.add_argument("--devices", nargs="*", help="camera nodes (default: auto-detect)")
    p.add_argument("--port", default="8554")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--bitrate", type=int, default=2000, help="kbit/s per camera")
    p.add_argument("--format", choices=["mjpeg", "yuyv"], default="mjpeg",
                   help="camera capture format (mjpeg supports higher res/fps)")
    p.add_argument("--encoder", choices=["x264", "nvenc"], default="x264",
                   help="x264 = CPU (default); nvenc = Jetson hardware encoder (nvv4l2h264enc)")
    p.add_argument("--latency-ms", type=int, default=0,
                   help="RTSP server-side jitter buffer in ms (GStreamer default 200)")
    a = p.parse_args()

    Gst.init(None)
    devices = a.devices or find_cameras()
    if not devices:
        sys.exit("No V4L2 capture devices found.")

    server = GstRtspServer.RTSPServer()
    server.set_service(a.port)
    mounts = server.get_mount_points()

    ip = local_ip()
    print(f"Found {len(devices)} camera(s). Streams:")
    for i, dev in enumerate(devices):
        factory = GstRtspServer.RTSPMediaFactory()
        factory.set_launch(build_pipeline(dev, a))
        factory.set_shared(True)   # multiple clients share one camera pipeline
        factory.set_latency(a.latency_ms)
        mounts.add_factory(f"/cam{i}", factory)
        print(f"  {dev}  ->  rtsp://{ip}:{a.port}/cam{i}")

    if server.attach(None) == 0:
        sys.exit(f"Failed to bind RTSP server on port {a.port}")

    loop = GLib.MainLoop()
    signal.signal(signal.SIGINT, lambda *_: loop.quit())
    signal.signal(signal.SIGTERM, lambda *_: loop.quit())
    print("Press Ctrl+C to stop.")
    loop.run()


if __name__ == "__main__":
    main()

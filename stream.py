#!/usr/bin/env python3
"""
VGA video streamer for mda_vga ESP32 project.
Sends Bayer-dithered 1-bit frames over USB serial.

Usage:
    python stream.py <source> <port> [fps]

    source  path to a video file (any format ffmpeg supports), or
            '0' / '1' / ... for webcam index
    port    serial port, e.g. /dev/ttyACM0 or COM3
    fps     target frame rate (default: auto based on serial speed)

Examples:
    python stream.py video.mkv /dev/ttyACM0
    python stream.py 0 /dev/ttyACM0

Dependencies:
    pip install pyserial pillow numpy
    pip install opencv-python   # only needed for webcam mode

Frame format sent to ESP32:
    [0xAB 0xCD 0xEF 0x01] + 28000 bytes
    28000 = 640/8 * 350, MSB-first, row-major, 1-bit per pixel
"""

import sys
import time
import subprocess
import shutil

try:
    import serial
except ImportError:
    sys.exit("Missing: pip install pyserial")

try:
    from PIL import Image
except ImportError:
    sys.exit("Missing: pip install pillow")

import numpy as np

SCREEN_W      = 640
SCREEN_H      = 350
BYTES_PER_ROW = SCREEN_W // 8
FRAME_BYTES   = BYTES_PER_ROW * SCREEN_H   # 28000
SYNC          = bytes([0xAB, 0xCD, 0xEF, 0x01])
BAUD          = 921600

# 8×8 Bayer ordered dither matrix — fixed spatial pattern means no frame-to-frame
# dot dancing (unlike Floyd-Steinberg which re-diffuses error every frame).
_BAYER = np.array([
    [ 0, 32,  8, 40,  2, 34, 10, 42],
    [48, 16, 56, 24, 50, 18, 58, 26],
    [12, 44,  4, 36, 14, 46,  6, 38],
    [60, 28, 52, 20, 62, 30, 54, 22],
    [ 3, 35, 11, 43,  1, 33,  9, 41],
    [51, 19, 59, 27, 49, 17, 57, 25],
    [15, 47,  7, 39, 13, 45,  5, 37],
    [63, 31, 55, 23, 61, 29, 53, 21],
], dtype=np.float32) / 64.0

_BAYER_TILED = np.tile(_BAYER,
                       (SCREEN_H // 8 + 1, SCREEN_W // 8 + 1))[:SCREEN_H, :SCREEN_W]


def dither_gray(gray_np) -> bytes:
    binary = ((gray_np / 255.0) > _BAYER_TILED).astype(np.uint8) * 255
    img  = Image.fromarray(binary)
    img  = img.convert("1", dither=Image.Dither.NONE)
    data = img.tobytes()
    assert len(data) == FRAME_BYTES
    return data


# ── File mode ─────────────────────────────────────────────────────────────────

def get_source_fps(path) -> float:
    if not shutil.which("ffprobe"):
        return 30.0
    try:
        out = subprocess.check_output([
            "ffprobe", "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", "stream=r_frame_rate",
            "-of", "default=noprint_wrappers=1:nokey=1",
            path,
        ], stderr=subprocess.DEVNULL, text=True).strip()
        num, den = out.split("/")
        return float(num) / float(den)
    except Exception:
        return 30.0


def ffmpeg_frame_iter(path, source_fps):
    """Yield grayscale frames, skipping ahead based on wall clock.

    After each frame is transmitted, we check how far through the video the
    wall clock says we should be and jump to that source frame.  This means
    the playback duration always matches the source duration regardless of
    how long encoding + serial transfer actually took.
    """
    if not shutil.which("ffmpeg"):
        sys.exit("ffmpeg not found — install it or convert your file to h264 first.")

    cmd = [
        "ffmpeg", "-hide_banner",
        "-i", path,
        "-vf", f"scale={SCREEN_W}:{SCREEN_H}",
        "-pix_fmt", "gray",
        "-r", f"{source_fps:.3f}",
        "-f", "rawvideo",
        "pipe:1",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    raw_bytes = SCREEN_W * SCREEN_H

    t_start            = None   # set on first yield so t=0 aligns with first frame sent
    source_idx         = 0
    next_yield_idx     = 0      # skip source frames until we reach this index

    try:
        while True:
            chunk = proc.stdout.read(raw_bytes)
            if len(chunk) < raw_bytes:
                break

            if source_idx >= next_yield_idx:
                frame = np.frombuffer(chunk, dtype=np.uint8).reshape(SCREEN_H, SCREEN_W)

                if t_start is None:
                    t_start = time.perf_counter()

                yield frame

                # After the frame has been encoded + sent, decide which source
                # frame should be next to keep wall-clock sync.
                elapsed        = time.perf_counter() - t_start
                next_yield_idx = max(source_idx + 1, int(elapsed * source_fps))

            source_idx += 1
    finally:
        proc.stdout.close()
        proc.wait()


# ── Webcam mode ───────────────────────────────────────────────────────────────

def webcam_frame_iter(index):
    try:
        import cv2
    except ImportError:
        sys.exit("Webcam mode needs opencv-python: pip install opencv-python")

    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        sys.exit(f"Cannot open webcam {index}")

    try:
        while True:
            ret, bgr = cap.read()
            if not ret:
                break
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            gray = cv2.resize(gray, (SCREEN_W, SCREEN_H))
            yield gray
    finally:
        cap.release()


# ── Send loop ─────────────────────────────────────────────────────────────────

def send_frames(src, ser, frame_idx, t_start):
    for gray in src:
        t0 = time.perf_counter()
        ser.write(SYNC + dither_gray(gray))
        ser.flush()

        frame_idx += 1
        actual_fps = frame_idx / (time.perf_counter() - t_start)
        tx_ms      = (time.perf_counter() - t0) * 1000
        print(f"\rFrame {frame_idx:6d}   {actual_fps:5.2f} fps   tx {tx_ms:.0f} ms   ",
              end="", flush=True)

    return frame_idx


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)

    source    = sys.argv[1]
    port      = sys.argv[2]
    is_webcam = source.isdigit()
    source_fps = get_source_fps(source) if not is_webcam else 30.0

    ser = serial.Serial()
    ser.port     = port
    ser.baudrate = BAUD
    ser.timeout  = 2
    ser.dtr      = False
    ser.rts      = False
    ser.open()
    time.sleep(0.5)
    ser.reset_input_buffer()

    print(f"Source : {source}  ({'webcam' if is_webcam else 'file via ffmpeg'})")
    print(f"Src fps: {source_fps:.3f}")
    print(f"Output : {SCREEN_W}x{SCREEN_H}  {FRAME_BYTES} bytes/frame")
    print(f"Port   : {port}  {BAUD} baud")
    print("Press Ctrl-C to stop.\n")

    frame_idx = 0
    t_start   = time.perf_counter()

    try:
        while True:
            src = (webcam_frame_iter(int(source)) if is_webcam
                   else ffmpeg_frame_iter(source, source_fps))
            frame_idx = send_frames(src, ser, frame_idx, t_start)
            if is_webcam:
                break

    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        ser.close()


if __name__ == "__main__":
    main()

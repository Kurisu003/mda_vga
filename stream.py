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

SCREEN_W      = 320   # logical pixels (displayed 2× wide on 640-px VGA output)
SCREEN_H      = 175   # logical lines  (displayed 2× tall on 350-line VGA output)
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
    """Yield grayscale frames at a rate matching the serial bandwidth.

    Uses a fixed step derived from baud rate so every pair of displayed frames
    covers the same amount of source video — no alternating 7/8/7/8 skip that
    makes some transitions look bigger than others.  Wall-clock catchup only
    fires if encoding genuinely falls behind.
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

    achievable_fps = BAUD / 10 / (FRAME_BYTES + len(SYNC))
    step           = max(1, round(source_fps / achievable_fps))

    t_start        = None
    source_idx     = 0
    next_yield_idx = 0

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

                elapsed        = time.perf_counter() - t_start
                next_yield_idx = max(source_idx + step, int(elapsed * source_fps))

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
    ema = None  # exponential moving average of gray frames
    for gray in src:
        # Temporal blend: 75% current frame + 25% running average of previous frames.
        # Consecutive frames become more similar before dithering, so the Bayer
        # pattern evolves gradually rather than jumping — reduces visual jitter.
        gf  = gray.astype(np.float32)
        ema = gf if ema is None else 0.75 * gf + 0.25 * ema

        t0 = time.perf_counter()
        ser.write(SYNC + dither_gray(ema.astype(np.uint8)))
        ser.flush()

        frame_idx += 1
        actual_fps = frame_idx / (time.perf_counter() - t_start)
        tx_ms      = (time.perf_counter() - t0) * 1000
        print(f"\rFrame {frame_idx:6d}   {actual_fps:5.2f} fps   tx {tx_ms:.0f} ms   ",
              end="", flush=True)

    return frame_idx


# ── Audio ─────────────────────────────────────────────────────────────────────

def start_audio(path):
    """Play audio from *path* in the background via ffplay.

    Returns the subprocess, or None if ffplay is not installed.
    The video uses wall-clock frame selection so it advances at real-time speed;
    starting audio here keeps them in sync for the duration of the file.
    """
    if not shutil.which("ffplay"):
        print("ffplay not found — no audio (install ffmpeg suite to enable)")
        return None
    return subprocess.Popen(
        ["ffplay", "-nodisp", "-loop", "0", path],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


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

    audio_proc = start_audio(source) if not is_webcam else None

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
        if audio_proc and audio_proc.poll() is None:
            audio_proc.kill()
            audio_proc.wait()
        ser.close()


if __name__ == "__main__":
    main()

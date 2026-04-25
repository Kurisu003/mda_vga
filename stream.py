#!/usr/bin/env python3
"""
VGA video streamer for mda_vga ESP32 project.
Sends Bayer-dithered 1-bit frames over USB serial.

Usage:
    python stream.py <source> <port>

    source  path to a video file (any format ffmpeg supports),
            '0' / '1' / ... for webcam index, or
            'text' for interactive text/typing mode
    port    serial port, e.g. /dev/ttyACM0 or COM3

Examples:
    python stream.py video.mkv /dev/ttyACM0
    python stream.py 0 /dev/ttyACM0
    python stream.py text /dev/ttyACM0

Dependencies:
    pip install pyserial pillow numpy
    pip install opencv-python   # only needed for webcam mode

Frame format sent to ESP32:
    [0xAB 0xCD 0xEF 0x01] + 7000 bytes
    7000 = 320/8 * 175, MSB-first, row-major, 1-bit per pixel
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
    from PIL import Image, ImageDraw, ImageFont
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


# ── Text mode ─────────────────────────────────────────────────────────────────

def _best_font():
    """Bold monospace font at a size legible on a 1-bit 320×175 display."""
    candidates = [
        "/usr/share/fonts/TTF/DejaVuSansMono-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
        "/usr/share/fonts/noto/NotoSansMono-Bold.ttf",
        "/usr/share/fonts/liberation/LiberationMono-Bold.ttf",
        "/usr/share/fonts/Adwaita/AdwaitaMono-Bold.ttf",
        "/usr/share/fonts/TTF/DejaVuSansMono.ttf",
        "/usr/share/fonts/liberation/LiberationMono-Regular.ttf",
    ]
    for p in candidates:
        try:
            return ImageFont.truetype(p, 14)
        except (IOError, OSError):
            pass
    try:
        return ImageFont.load_default(size=14)
    except TypeError:
        return ImageFont.load_default()


def text_mode(ser):
    """Interactive: type on PC, characters appear on the CRT."""
    import tty, termios, select, os, signal

    font = _best_font()
    try:
        bbox = font.getbbox("M")
        cw   = bbox[2] - bbox[0]
        lh   = bbox[3] - bbox[1] + 2   # line height
    except AttributeError:
        cw, lh = 6, 13

    cols = max(1, SCREEN_W // cw)
    rows = max(1, SCREEN_H // lh)

    # Extendable buffer — grows downward; view_top tracks the visible window.
    buf      = [[' '] * cols for _ in range(rows)]
    view_top = 0    # first visible row index in buf
    cr, cc   = 0, 0  # visual cursor within view
    sel      = None  # absolute (row, col) anchor, or None

    # ── cursor / viewport ────────────────────────────────────────────────────

    def ar():  # absolute row of cursor
        return view_top + cr

    def ensure(r):
        while r >= len(buf):
            buf.append([' '] * cols)

    def set_cur(new_ar, new_cc):
        nonlocal cr, cc, view_top
        new_ar = max(0, min(len(buf) - 1, new_ar))
        new_cc = max(0, min(cols - 1, new_cc))
        if new_ar < view_top:
            view_top = new_ar
        elif new_ar >= view_top + rows:
            view_top = new_ar - rows + 1
        cr = new_ar - view_top
        cc = new_cc

    # ── selection ────────────────────────────────────────────────────────────

    def pos_le(p1, p2):
        return p1[0] < p2[0] or (p1[0] == p2[0] and p1[1] <= p2[1])

    def sel_bounds():
        if sel is None:
            return None
        a, b = sel, (ar(), cc)
        return (a, b) if pos_le(a, b) else (b, a)

    def in_sel(abs_r, c):
        b = sel_bounds()
        if not b:
            return False
        (r0, c0), (r1, c1) = b
        if abs_r < r0 or abs_r > r1:
            return False
        if abs_r == r0 and c < c0:
            return False
        if abs_r == r1 and c > c1:
            return False
        return True

    def sel_text():
        b = sel_bounds()
        if not b:
            return ''
        (r0, c0), (r1, c1) = b
        lines = []
        for r in range(r0, min(r1 + 1, len(buf))):
            lo = c0 if r == r0 else 0
            hi = c1 if r == r1 else cols - 1
            lines.append(''.join(buf[r][lo:hi + 1]))
        return '\n'.join(ln.rstrip() for ln in lines)

    def delete_sel():
        nonlocal sel
        b = sel_bounds()
        if not b:
            return
        (r0, c0), (r1, c1) = b
        for r in range(r0, min(r1 + 1, len(buf))):
            lo = c0 if r == r0 else 0
            hi = c1 if r == r1 else cols - 1
            for c in range(lo, hi + 1):
                buf[r][c] = ' '
        sel = None
        set_cur(r0, c0)

    # ── rendering ────────────────────────────────────────────────────────────

    def render(cursor_on):
        img  = Image.new('1', (SCREEN_W, SCREEN_H), 0)
        draw = ImageDraw.Draw(img)
        for r in range(rows):
            abs_r = view_top + r
            if abs_r >= len(buf):
                break
            for c in range(cols):
                glyph = buf[abs_r][c]
                x, y  = c * cw, r * lh
                if in_sel(abs_r, c):
                    draw.rectangle([x, y, x + cw - 1, y + lh - 1], fill=1)
                    draw.text((x, y), glyph, fill=0, font=font)
                elif glyph != ' ':
                    draw.text((x, y), glyph, fill=1, font=font)
        if cursor_on:
            x, y = cc * cw, cr * lh
            draw.rectangle([x, y, x + cw - 1, y + lh - 1], fill=1)
        return img.tobytes()

    def send(cursor_on):
        ser.write(SYNC + render(cursor_on))
        ser.flush()

    # ── text operations ───────────────────────────────────────────────────────

    def put(glyph):
        ensure(ar())
        buf[ar()][cc] = glyph
        new_cc = cc + 1
        new_ar = ar()
        if new_cc >= cols:
            new_cc = 0
            new_ar += 1
            ensure(new_ar)
        set_cur(new_ar, new_cc)

    def newline():
        new_ar = ar() + 1
        ensure(new_ar)
        set_cur(new_ar, 0)

    def backspace():
        if cc > 0:
            buf[ar()][cc - 1] = ' '
            set_cur(ar(), cc - 1)
        elif ar() > 0:
            buf[ar() - 1][cols - 1] = ' '
            set_cur(ar() - 1, cols - 1)

    def fwd_delete():
        if ar() < len(buf):
            row = buf[ar()]
            del row[cc]
            row.append(' ')

    def move(dr, dc, shift):
        nonlocal sel
        if shift:
            if sel is None:
                sel = (ar(), cc)
        else:
            sel = None
        set_cur(ar() + dr, cc + dc)

    # ── clipboard ─────────────────────────────────────────────────────────────

    def clip_copy():
        text = sel_text() if sel else '\n'.join(''.join(row).rstrip() for row in buf)
        for cmd, args in [(['wl-copy'], []),
                          (['xclip'], ['-selection', 'clipboard']),
                          (['xsel'], ['--clipboard', '--input'])]:
            if shutil.which(cmd[0]):
                proc = subprocess.Popen(cmd + args, stdin=subprocess.PIPE,
                                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                proc.stdin.write(text.encode())
                proc.stdin.close()
                return

    def clip_paste():
        for cmd in [['wl-paste', '--no-newline'],
                    ['xclip', '-selection', 'clipboard', '-o'],
                    ['xsel', '--clipboard', '--output']]:
            if shutil.which(cmd[0]):
                res = subprocess.run(cmd, capture_output=True)
                if res.returncode == 0:
                    return res.stdout.decode('utf-8', errors='replace')
        return ''

    # ── input loop ────────────────────────────────────────────────────────────

    print(f"Text mode: {cols}×{rows} chars  (Ctrl+D to exit)\n")
    fd  = sys.stdin.fileno()
    old = termios.tcgetattr(fd)

    def rd():
        return os.read(fd, 1).decode('latin-1')

    def peek(timeout=0.05):
        got, _, _ = select.select([fd], [], [], timeout)
        return bool(got)

    def read_csi():
        seq = ''
        for _ in range(16):
            if not peek():
                break
            b = rd()
            seq += b
            if b.isalpha() or b == '~':
                break
        return seq

    old_sigint = signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        tty.setraw(fd)
        send(True)
        last_blink = time.perf_counter()
        blink      = True
        while True:
            wait = 0.5 - (time.perf_counter() - last_blink)
            if not peek(max(0.0, wait)):
                blink = not blink
                send(blink)
                last_blink = time.perf_counter()
                continue

            ch_in = rd()
            if   ch_in == '\x04':   # Ctrl+D: quit
                break
            elif ch_in == '\x01':   # Ctrl+A: select all
                sel = (0, 0)
                set_cur(len(buf) - 1, cols - 1)
            elif ch_in == '\x03':   # Ctrl+C: copy
                clip_copy()
            elif ch_in == '\x16':   # Ctrl+V: paste
                sel = None
                for glyph in clip_paste():
                    if glyph == '\n':       newline()
                    elif ord(glyph) >= 32:  put(glyph)
            elif ch_in == '\x1b':
                if peek():
                    ch2 = rd()
                    if ch2 == '[':
                        seq = read_csi()
                        if   seq == 'A':    move(-1,  0, False)
                        elif seq == 'B':    move( 1,  0, False)
                        elif seq == 'C':    move( 0,  1, False)
                        elif seq == 'D':    move( 0, -1, False)
                        elif seq in ('1;5A', '1;2A', 'a'): move(-1,  0, True)
                        elif seq in ('1;5B', '1;2B', 'b'): move( 1,  0, True)
                        elif seq in ('1;5C', '1;2C', 'c'): move( 0,  1, True)
                        elif seq in ('1;5D', '1;2D', 'd'): move( 0, -1, True)
                        elif seq == '3~':
                            if sel is not None: delete_sel()
                            else:               fwd_delete()
                        else:
                            # unknown sequence — print hex to stderr for debugging
                            import sys as _sys
                            _sys.stderr.write(f'ESC[{seq!r}\n')
                    elif ch2 == 'O':   # application-cursor-key mode
                        if peek():
                            ch3 = rd()
                            if   ch3 == 'A': move(-1,  0, False)
                            elif ch3 == 'B': move( 1,  0, False)
                            elif ch3 == 'C': move( 0,  1, False)
                            elif ch3 == 'D': move( 0, -1, False)
            elif ch_in in ('\r', '\n'):
                sel = None;  newline()
            elif ch_in in ('\x7f', '\x08'):
                if sel is not None: delete_sel()
                else:               backspace()
            elif ord(ch_in) >= 32:
                delete_sel();  put(ch_in)

            blink = True
            send(True)
            last_blink = time.perf_counter()
    finally:
        signal.signal(signal.SIGINT, old_sigint)
        termios.tcsetattr(fd, termios.TCSADRAIN, old)
        print()


# ── Key test ──────────────────────────────────────────────────────────────────

def keytest():
    """Print raw hex bytes for every keypress so you can see what the terminal sends."""
    import tty, termios, os, signal
    fd  = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    os.write(fd, b"Keytest: press keys to see codes. Ctrl+D to exit.\r\n")
    try:
        tty.setraw(fd)
        while True:
            chunk = os.read(fd, 32)
            if chunk == b'\x04':
                break
            hex_str = ' '.join(f'{b:02x}' for b in chunk)
            vis     = ''.join(chr(b) if 32 <= b < 127 else '.' for b in chunk)
            os.write(sys.stdout.fileno(), f'  {hex_str}   {vis!r}\r\n'.encode())
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)
        signal.signal(signal.SIGINT, signal.SIG_DFL)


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
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)

    if sys.argv[1] == 'keytest':
        keytest()
        return

    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)

    source    = sys.argv[1]
    port      = sys.argv[2]
    is_text   = source == 'text'
    is_webcam = source.isdigit()
    source_fps = get_source_fps(source) if not is_webcam and not is_text else 30.0

    ser = serial.Serial()
    ser.port     = port
    ser.baudrate = BAUD
    ser.timeout  = 2
    ser.dtr      = False
    ser.rts      = False
    ser.open()
    time.sleep(0.5)
    ser.reset_input_buffer()

    print(f"Output : {SCREEN_W}x{SCREEN_H}  {FRAME_BYTES} bytes/frame")
    print(f"Port   : {port}  {BAUD} baud")

    if is_text:
        try:
            text_mode(ser)
        finally:
            ser.close()
        return

    print(f"Source : {source}  ({'webcam' if is_webcam else 'file via ffmpeg'})")
    print(f"Src fps: {source_fps:.3f}")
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

"""Listen to the machine while it trains: three spectrograms, each beside its telemetry.

Usage: uv run python -I acoustic_emission.py [--at now step:300 step:12000] [--seconds 20]
       [--device hw:1,0] [--log work/hd-full/training.log] [--out work/acoustics]

Each trigger waits (for "step:N", until training.log reaches step N), then records
from the microphone with arecord while sampling GPU power, CPU load, hottest
thermal zone and training step every 0.25 s. Output per trigger: WAV, PNG
(spectrogram above, telemetry traces below) and one line in summary.txt.

The decoding idea: fan noise is broadband and tracks temperature over tens of
seconds; coil whine sits above ~2 kHz and is amplitude-modulated by the power
draw, so it pulses once per training iteration. The modulation spectrum of the
whine envelope should peak near the iteration rate read from the log.
"""

import argparse
import re
import subprocess
import time
import wave
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

STEP = re.compile(rb"^\s*(\d+) \([\d.]+%\)", re.MULTILINE)


def training_step(log: Path) -> int | None:
    if not log.exists():
        return None
    with log.open("rb") as f:
        f.seek(max(0, log.stat().st_size - 200_000))
        steps = STEP.findall(f.read())
    return int(steps[-1]) if steps else None


def telemetry(log: Path) -> dict[str, float]:
    smi = subprocess.run(
        ["nvidia-smi", "--query-gpu=power.draw,utilization.gpu", "--format=csv,noheader,nounits"],
        check=False, capture_output=True, text=True,
    ).stdout.split(",")  # fmt: skip
    zones = Path("/sys/class/thermal").glob("thermal_zone*/temp")
    step = training_step(log)
    return {
        "gpu W": float(smi[0]) if len(smi) == 2 else np.nan,
        "gpu %": float(smi[1]) if len(smi) == 2 else np.nan,
        "load": float(Path("/proc/loadavg").read_text().split()[0]),
        "max C": max(int(z.read_text()) for z in zones) / 1000,
        "step": np.nan if step is None else float(step),
    }


def record(
    wav: Path, seconds: int, device: str | None, log: Path
) -> list[tuple[float, dict]]:
    cmd = [
        "arecord",
        "-q",
        "-f",
        "S16_LE",
        "-c",
        "1",
        "-r",
        "48000",
        "-d",
        str(seconds),
    ]
    proc = subprocess.Popen([*cmd, *(["-D", device] if device else []), str(wav)])
    samples, t0 = [], time.monotonic()
    while proc.poll() is None:
        samples.append((time.monotonic() - t0, telemetry(log)))
        time.sleep(0.25)
    if proc.returncode:
        raise SystemExit(
            "arecord failed: no microphone? check `arecord -l` and pass --device"
        )
    return samples


def spectrogram(x: np.ndarray, n: int = 4096, hop: int = 1024) -> np.ndarray:
    frames = np.lib.stride_tricks.sliding_window_view(x, n)[::hop] * np.hanning(n)
    return 20 * np.log10(np.abs(np.fft.rfft(frames, axis=1)) + 1e-9)  # [time, freq] dB


def whine_rhythm(x: np.ndarray, rate: int) -> float:
    """Peak of the 2-60 Hz modulation spectrum of the >2 kHz envelope, in Hz."""
    spec = np.fft.rfft(x)
    spec[: int(2000 * len(x) / rate)] = 0
    env = np.abs(np.fft.irfft(spec, len(x)))
    env = env[: len(env) // 240 * 240].reshape(-1, 240).mean(1)  # 200 Hz envelope
    mod = np.abs(np.fft.rfft(env - env.mean()))
    hz = np.fft.rfftfreq(len(env), 1 / 200)
    band = (hz > 2) & (hz < 60)
    return float(hz[band][mod[band].argmax()])


def draw(db: np.ndarray, samples: list, png: Path, title: str) -> None:
    lo, hi = np.percentile(db, [5, 99.5])
    img = np.clip((db.T[::-1] - lo) / (hi - lo), 0, 1)  # high frequencies on top
    rgb = (np.stack([img**0.6, img**1.5, img**4 * 0.6 + img * 0.2], -1) * 255).astype(
        np.uint8
    )
    spec = Image.fromarray(rgb).resize((1200, 500))
    keys = list(samples[0][1])
    canvas = Image.new("RGB", (1200, 520 + 70 * len(keys)), "black")
    canvas.paste(spec, (0, 20))
    d = ImageDraw.Draw(canvas)
    d.text((6, 4), f"{title}   0-24 kHz, log scale dB", fill="white")
    t_end = samples[-1][0] or 1
    for i, k in enumerate(keys):
        top, v = 530 + 70 * i, np.array([s[1][k] for s in samples])
        if np.isnan(v).all():
            continue
        span = (np.nanmin(v), np.nanmax(v))
        pts = [(1200 * t / t_end, top + 55 - 50 * (y - span[0]) / ((span[1] - span[0]) or 1))
               for (t, _), y in zip(samples, v) if not np.isnan(y)]  # fmt: skip
        if len(pts) > 1:
            d.line(pts, fill=(120, 220, 255), width=2)
        d.text((6, top), f"{k}: {span[0]:.1f} - {span[1]:.1f}", fill="white")
    canvas.save(png)


def wait_for(trigger: str, log: Path) -> None:
    if trigger.startswith("step:"):
        target = int(trigger[5:])
        while (training_step(log) or -1) < target:
            time.sleep(10)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--at", nargs="+", default=["now", "step:300", "step:12000"])
    p.add_argument("--seconds", type=int, default=20)
    p.add_argument("--device")
    p.add_argument("--log", type=Path, default=Path("work/hd-full/training.log"))
    p.add_argument("--out", type=Path, default=Path("work/acoustics"))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for trigger in a.at:
        wait_for(trigger, a.log)
        stamp = time.strftime("%H%M%S")
        wav = a.out / f"{stamp}-{trigger.replace(':', '')}.wav"
        samples = record(wav, a.seconds, a.device, a.log)
        with wave.open(str(wav)) as w:
            rate, x = (
                w.getframerate(),
                np.frombuffer(w.readframes(w.getnframes()), "<i2") / 32768,
            )
        # With no capture hardware, ALSA's default falls back to a null source of zeros.
        if np.abs(x).max() == 0:
            raise SystemExit(
                f"{wav}: silence, no microphone; see `arecord -l`, pass --device"
            )
        rhythm = whine_rhythm(x, rate)
        steps = [s[1]["step"] for s in samples if not np.isnan(s[1]["step"])]
        it_hz = (
            (steps[-1] - steps[0]) / samples[-1][0] if len(steps) > 1 else float("nan")
        )
        line = f"{stamp} {trigger}: whine pulses {rhythm:.1f} Hz, training {it_hz:.1f} it/s"
        draw(spectrogram(x), samples, wav.with_suffix(".png"), line)
        with (a.out / "summary.txt").open("a") as f:
            f.write(line + "\n")
        print(line)


if __name__ == "__main__":
    main()

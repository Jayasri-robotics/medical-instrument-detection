"""Plot raw and filtered paths from path.csv and measure the 8 Hz shake.

Usage:  python plot_path.py
Output: filter_plot.png
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FPS, SHAKE_HZ = 30, 8.0
data = np.genfromtxt("path.csv", delimiter=",", names=True)


def shake(values):
    """Size of the SHAKE_HZ component, skipping the first second."""
    v = values[FPS:] - np.mean(values[FPS:])
    t = np.arange(len(v)) / FPS
    window = np.hanning(len(v))
    return 2 * abs(np.sum(v * window * np.exp(-2j * np.pi * SHAKE_HZ * t))) / window.sum()


fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
time = data["frame"] / FPS
for ax, axis in zip(axes, ("x", "y")):
    raw, filtered = data[f"raw_{axis}"], data[f"filtered_{axis}"]
    before, after = shake(raw), shake(filtered)
    reduction = 100 * (1 - after / before)
    print(f"{axis}: 8 Hz shake {before:.1f} px -> {after:.1f} px ({reduction:.0f}% less)")
    ax.plot(time, raw, color="red", label="raw")
    ax.plot(time, filtered, color="green", label="filtered")
    ax.set_ylabel(f"{axis} (pixels)")
    ax.set_title(f"{axis}: {SHAKE_HZ:.0f} Hz shake reduced by {reduction:.0f}% (synthetic test)")
    ax.legend(loc="upper right")
axes[1].set_xlabel("time (s)")
plt.tight_layout()
plt.savefig("filter_plot.png", dpi=150)
print("Saved filter_plot.png")

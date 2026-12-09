#!/usr/bin/env python3
"""INS noise of a still-boat bag, from the .npz of bag_extract.py.

    python3 still_dock_stats.py still.npz

Prints the position and yaw spread and their correlation time (the time the
autocorrelation needs to fall to 1/e), for gps_noise_tau and heading_noise_tau
of quat_conversion_node. The boat at a dock still moves a little, so the
spread is an upper bound of the INS error.
"""
import sys

import numpy as np


def tau(x, tt, dt=0.1):
    g = np.arange(tt[0], tt[-1], dt)
    y = np.interp(g, tt, x)
    y = y - y.mean()
    f = np.fft.rfft(y, 2 * len(y))
    ac = np.fft.irfft(f * np.conj(f))[:len(y)]
    ac /= ac[0]
    return np.argmax(ac < np.exp(-1)) * dt


def main(path):
    d = np.load(path)
    n = d["sbg__ekf_nav"]
    n = n[np.argsort(n[:, 1])]
    t = n[:, 1]
    print(f"duration {t[-1] - t[0]:.1f} s, nav rate {len(t) / (t[-1] - t[0]):.0f} Hz, "
          f"max stamp gap {np.diff(t).max():.3f} s")
    modes, counts = np.unique(n[:, 11], return_counts=True)
    print("solution modes", dict(zip(modes.astype(int).tolist(), counts.tolist())))
    lat, lon = n[:, 2], n[:, 3]
    r = 6378137.0
    north = np.radians(lat - lat.mean()) * r
    east = np.radians(lon - lon.mean()) * r * np.cos(np.radians(lat.mean()))
    print(f"position std N {north.std():.3f} E {east.std():.3f} m, "
          f"range N {np.ptp(north):.2f} E {np.ptp(east):.2f} m, "
          f"tau N {tau(north, t):.1f} E {tau(east, t):.1f} s")
    print(f"EKF position accuracy median N {np.median(n[:, 8]):.3f} E {np.median(n[:, 9]):.3f} m")
    e = d["sbg__ekf_euler"]
    e = e[np.argsort(e[:, 1])]
    yaw = np.degrees(np.unwrap(e[:, 4]))
    print(f"yaw mean {yaw.mean():.2f} std {yaw.std():.3f} range {np.ptp(yaw):.2f} deg, "
          f"tau {tau(yaw, e[:, 1]):.1f} s, EKF yaw accuracy median {np.degrees(np.median(e[:, 7])):.3f} deg")
    print(f"roll std {np.degrees(e[:, 2].std()):.2f} pitch std {np.degrees(e[:, 3].std()):.2f} deg")
    if "sbg__gps_hdt" in d:
        h = d["sbg__gps_hdt"]
        print(f"gps_hdt heading mean {h[:, 2].mean():.2f} std {h[:, 2].std():.2f} deg, "
              f"accuracy median {np.median(h[:, 3]):.2f}, status {np.unique(h[:, 4]).tolist()}")


if __name__ == "__main__":
    main(sys.argv[1])

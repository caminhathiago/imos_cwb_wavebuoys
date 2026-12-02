"""MEM directional spectrum plots (port of MATLAB wavebuoy_tools make_MEM_plot.m).

estimate   Maximum Entropy Method of Lygre & Krogstad (1986), as MATLAB
           spectral_tools/lygre_krogstad.m (Sofar) / lygre_krogstad_MC.m (Datawell):
           directional distribution on a 3 deg grid alpha, normalised per frequency and
           multiplied by the energy density.
direction  plotted direction (nautical "from", clockwise from north):
             Sofar     (270 - alpha) mod 360   (lygre_krogstad.m remaps to the
                                                geographic frame and plots on it)
             Datawell  alpha                   (theta is already nautical; MATLAB gets
                                                the same through lygre_krogstad_MC.m's
                                                remap + its unsorted ndirec axis)
           the 360 deg column repeats 0 deg (MATLAB appended column 1, which is only
           0 deg for Sofar).
plot       energy interpolated (linear, as MATLAB griddata) onto periods 5..25 s
           (0.2 s) x direction (0.05 deg), normalised by its maximum; polar plot as
           polarPcolor_final.m: 5 s at the rim, 25 s at the centre, 13 spokes (30 deg),
           5 circles; jet(150) with a grey floor and a 10-step grey->blue ramp; Hs / Tp /
           Dp text; title = site-local time; JPG at 200 dpi.
"""

from __future__ import annotations

import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from scipy.interpolate import griddata  # noqa: E402

DTHETA = 3.0
PERIODS = np.arange(5.0, 25.0 + 1e-9, 0.2)  # fnew in make_MEM_plot.m
DIR_STEP = 0.05  # dnew step in make_MEM_plot.m
N_CIRCLES, N_SPOKES = 5, 13
FIG_PX, DPI = (668, 571), 200


# =============================================================================
# estimate
# =============================================================================


def lygre_krogstad(
    a1, b1, a2, b2, energy, dtheta: float = DTHETA
) -> tuple[np.ndarray, np.ndarray]:
    """(alpha [deg], E[freq, alpha]) -- energy distribution over direction alpha (L&K frame)."""
    c1 = np.asarray(a1, float) + 1j * np.asarray(b1, float)
    c2 = np.asarray(a2, float) + 1j * np.asarray(b2, float)

    with np.errstate(divide="ignore", invalid="ignore"):
        p1 = (c1 - c2 * np.conj(c1)) / (1 - np.abs(c1) ** 2)
        p2 = c2 - c1 * p1
        x1 = 1 - p1 * np.conj(c1) - p2 * np.conj(c2)
        alpha = np.arange(0.0, 359.9, dtheta)
        a = np.deg2rad(alpha)[None, :]
        y1 = (
            np.abs(1 - p1[:, None] * np.exp(-1j * a) - p2[:, None] * np.exp(-2j * a))
            ** 2
        )
        s = np.real(x1[:, None] / y1)
        sn = s / (s.sum(axis=1, keepdims=True) * dtheta)

    return alpha, sn * np.asarray(energy, float)[:, None]


def plot_directions(alpha: np.ndarray, instrument: str) -> np.ndarray:
    return (
        np.mod(270.0 - alpha, 360.0) if instrument == "sofar" else np.mod(alpha, 360.0)
    )


def polar_grid(
    frequency, energy_dir: np.ndarray, directions: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Energy on PERIODS x fine directions, normalised to its maximum (NaN outside the data)."""
    order = np.argsort(directions)
    d = np.append(directions[order], 360.0)
    e = energy_dir[:, order]
    e = np.hstack([e, e[:, :1]])  # 360 deg = 0 deg
    period = 1.0 / np.asarray(frequency, float)
    dd, pp = np.meshgrid(d, period)
    ok = np.isfinite(e) & np.isfinite(pp)
    d_new = np.arange(d.min(), d.max() + 1e-9, DIR_STEP)
    gd, gp = np.meshgrid(d_new, PERIODS)
    z = griddata((dd[ok], pp[ok]), e[ok], (gd, gp), method="linear")
    peak = np.nanmax(z) if np.isfinite(z).any() else np.nan

    return d_new, PERIODS, z / peak


# =============================================================================
# plot
# =============================================================================


def _colormap() -> ListedColormap:
    jet = plt.get_cmap("jet")(np.linspace(0, 1, 150))[:, :3]
    jet[0] = 0.9
    ramp = np.linspace(jet[0], jet[1], 10)

    return ListedColormap(np.vstack([jet[:1], ramp, jet[1:]]))


def render(
    d_new: np.ndarray,
    periods: np.ndarray,
    z: np.ndarray,
    hs: float,
    tp: float,
    dp: float,
    local_title: str,
) -> bytes:
    """polarPcolor_final.m layout -> JPG bytes."""
    r_range = periods.max() - periods.min()
    # 5 s rim (1.25), 25 s centre (0.25)
    radius = (periods.max() + periods.min() - periods) / r_range
    th = np.deg2rad(d_new)
    r_e, th_e = _edges(radius), _edges(th)  # cell edges (polar grid)
    xx, yy = r_e[:, None] * np.sin(th_e)[None, :], r_e[:, None] * np.cos(th_e)[None, :]

    fig = plt.figure(figsize=(FIG_PX[0] / 100, FIG_PX[1] / 100), dpi=100, facecolor="w")
    ax = fig.add_axes([0.24, 0.08, 0.66, 0.8])
    mesh = ax.pcolormesh(
        xx,
        yy,
        np.ma.masked_invalid(z),
        cmap=_colormap(),
        vmin=0,
        vmax=1,
        shading="flat",
        rasterized=True,
    )
    ax.set_aspect("equal")
    ax.axis("off")

    circles = np.linspace(periods.min(), periods.max(), N_CIRCLES)
    contour = (circles - circles[0]) / r_range + periods.min() / r_range
    spokes = np.linspace(0, 360, N_SPOKES)

    for s in spokes:  # spokes, 0 deg = north, clockwise
        ax.plot(
            np.sin(np.deg2rad(s)) * contour, np.cos(np.deg2rad(s)) * contour, "k-", lw=1
        )

        if s < 360:
            ax.text(
                1.08 * contour[-1] * np.sin(np.deg2rad(s)),
                1.08 * contour[-1] * np.cos(np.deg2rad(s)),
                f"{s:g}\N{DEGREE SIGN}",
                ha="center",
                va="center",
                fontweight="bold",
                fontsize=12,
            )

    ring = np.linspace(0, 2 * np.pi, 200)
    position = 0.51 * (spokes[round(N_CIRCLES / 2) - 1] + spokes[round(N_CIRCLES / 2)])

    # circles + period labels (25 s inner ... 5 s outer)
    for c, label in zip(contour, circles[::-1]):
        ax.plot(c * np.sin(ring), c * np.cos(ring), "k-", lw=1)
        ax.text(
            c * np.cos(np.deg2rad(145 - position)),
            c * np.sin(np.deg2rad(145 - position)) - 0.06,
            f"{round(label):d} s",
            ha="right",
            va="baseline",
            fontweight="bold",
            fontsize=12,
        )

    cax = fig.add_axes([0.13, 0.12, 0.03, 0.72])
    cb = fig.colorbar(mesh, cax=cax)
    cb.ax.yaxis.set_ticks_position("left")
    cb.ax.yaxis.set_label_position("left")
    cb.set_label("Normalized Energy Density", fontsize=12, fontweight="bold")

    for t in cb.ax.get_yticklabels():
        t.set_fontweight("bold")
        t.set_fontsize(12)

    for y, txt in (
        (0.05, f"Hs = {_fmt(hs, 2)}m"),
        (0.0, f"Tp = {_fmt(tp, 1)}s"),
        (-0.05, f"Dp = {_fmt(dp, 0)}deg"),
    ):
        ax.text(0.83, y, txt, transform=ax.transAxes, fontweight="bold", fontsize=12)

    ax.set_title(local_title, fontsize=12, y=1.06)

    buf = io.BytesIO()
    fig.savefig(buf, format="jpg", dpi=DPI, facecolor="w")
    plt.close(fig)

    return buf.getvalue()


def _edges(c: np.ndarray) -> np.ndarray:
    """Cell edges around centres ``c`` (len + 1)."""
    mid = (c[1:] + c[:-1]) / 2

    return np.concatenate([[c[0] - (mid[0] - c[0])], mid, [c[-1] + (c[-1] - mid[-1])]])


def _fmt(v: float, digits: int) -> str:
    """MATLAB num2str(round(v, digits)): no trailing zeros; NaN -> 'NaN'."""

    if v is None or not np.isfinite(v):
        return "NaN"

    return f"{round(float(v), digits):g}" if digits else f"{round(float(v)):d}"


def mem_plot(
    instrument: str,
    frequency,
    energy,
    a1,
    b1,
    a2,
    b2,
    hs: float,
    tp: float,
    dp: float,
    time_utc: pd.Timestamp,
    timezone: str,
) -> bytes:
    """One spectrum -> MEM plot JPG bytes. Title as MATLAB: datestr(local time) + '(tz)'."""
    alpha, e = lygre_krogstad(a1, b1, a2, b2, energy)
    d_new, periods, z = polar_grid(frequency, e, plot_directions(alpha, instrument))

    if not np.isfinite(z).any():
        raise ValueError("no finite energy in the 5-25 s band")

    local = time_utc.tz_convert(timezone)

    return render(
        d_new, periods, z, hs, tp, dp, f"{local:%d-%b-%Y %H:%M:%S}({timezone})"
    )


def peak_direction(instrument: str, frequency, energy, a1, b1, a2, b2) -> float:
    """Direction of the maximum of the plotted grid (for checks against Dp)."""
    alpha, e = lygre_krogstad(a1, b1, a2, b2, energy)
    d_new, _, z = polar_grid(frequency, e, plot_directions(alpha, instrument))
    i = np.nanargmax(z)

    return float(d_new[i % z.shape[1]])

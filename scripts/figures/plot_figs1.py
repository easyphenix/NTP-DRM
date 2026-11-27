"""Draw Supplementary Fig. 1 (v1.0.0) experimental apparatus schematic in clean vector style."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

INK = "#263338"
TEAL = "#4A706E"
SLATE = "#687D88"
BARRIER = "#E7C5AA"
GAS_LINE = "#4A706E"
HV_LINE = "#A96652"
CARD_FILL = "#F5F6F4"
CARD_EDGE = "#BAC6C5"


def rounded_box(ax, x, y, w, h, title, subtitle=None, *, fc=CARD_FILL, ec=CARD_EDGE,
                title_size=8.2, sub_size=6.8, zorder=3):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle="round,pad=0.0,rounding_size=0.015",
                                fc=fc, ec=ec, lw=0.85, zorder=zorder))
    if subtitle:
        ax.text(x + w/2, y + h*0.70, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold", color=INK, zorder=zorder+1)
        ax.text(x + w/2, y + h*0.30, subtitle, ha="center", va="center",
                fontsize=sub_size, color="#4d5c5c", linespacing=1.1, zorder=zorder+1)
    else:
        ax.text(x + w/2, y + h/2, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold", color=INK, zorder=zorder+1)


def flow_arrow(ax, x0, y0, x1, y1, *, color=GAS_LINE, lw=1.15, zorder=2):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>",
                                 mutation_scale=9, lw=lw, color=color,
                                 shrinkA=0, shrinkB=0, zorder=zorder))


def draw_cylinder(ax, cx, bottom, w, h):
    body_h = h * 0.78
    ax.add_patch(FancyBboxPatch((cx - w/2, bottom), w, body_h,
                                boxstyle="round,pad=0.0,rounding_size=0.018",
                                fc="#E4ECEA", ec=SLATE, lw=0.9, zorder=3))
    ax.add_patch(Polygon([(cx - w*0.36, bottom + body_h),
                          (cx + w*0.36, bottom + body_h),
                          (cx + w*0.18, bottom + h*0.92),
                          (cx - w*0.18, bottom + h*0.92)],
                         closed=True, fc="#CFDCD9", ec=SLATE, lw=0.8, zorder=3))
    ax.add_patch(Rectangle((cx - w*0.10, bottom + h*0.92), w*0.20, h*0.08,
                           fc=INK, ec=INK, lw=0.6, zorder=3.2))
    ax.text(cx, bottom + body_h*0.52, "CH$_4$ / CO$_2$\ncylinder",
            ha="center", va="center", fontsize=7.5, fontweight="bold", color=INK,
            linespacing=1.15, zorder=4)


def draw_flowmeter(ax, cx, bottom, w, h, caption, *, cap_pos="right"):
    ax.add_patch(FancyBboxPatch((cx - w/2, bottom), w, h,
                                boxstyle="round,pad=0.0,rounding_size=0.008",
                                fc="#F7F9F8", ec=SLATE, lw=0.85, zorder=3))
    for k in range(1, 5):
        yk = bottom + h * (0.18 + 0.16 * k)
        ax.plot([cx - w*0.28, cx + w*0.28], [yk, yk], color="#9AA8A8", lw=0.6, zorder=3.2)
    ax.add_patch(Rectangle((cx - w*0.42, bottom), w*0.84, h*0.12,
                           fc="#D9C6B8", ec=SLATE, lw=0.6, zorder=3.3))
    if cap_pos == "right":
        ax.text(cx + w/2 + 0.010, bottom + h*0.52, caption, ha="left", va="center",
                fontsize=7.2, color=INK, linespacing=1.12, zorder=4)
    elif cap_pos == "top":
        ax.text(cx, bottom + h + 0.016, caption, ha="center", va="bottom",
                fontsize=7.2, color=INK, linespacing=1.12, zorder=4)
    else:
        ax.text(cx, bottom - 0.018, caption, ha="center", va="top",
                fontsize=7.2, color=INK, linespacing=1.12, zorder=4)


def draw_cold_trap(ax, cx, bottom, w, h):
    ax.add_patch(FancyBboxPatch((cx - w/2, bottom), w, h,
                                boxstyle="round,pad=0.0,rounding_size=0.015",
                                fc="#EAF2F4", ec="#748DA5", lw=0.85, zorder=3))
    ax.add_patch(Rectangle((cx - w*0.22, bottom + h*0.22), w*0.44, h*0.65,
                           fc="white", ec=SLATE, lw=0.75, zorder=3.2))
    ax.text(cx, bottom - 0.020, "Cold trap\n(273 K)", ha="center", va="top",
            fontsize=7.4, fontweight="bold", color=INK, linespacing=1.1, zorder=4)


def draw_reactor(ax, x0, x1, cy):
    r_outer = 0.072
    r_bar = 0.056
    r_gap = 0.041
    r_rod = 0.015
    L = x1 - x0

    cap_w = 0.024
    for cx in (x0 - cap_w*0.5, x1 - cap_w*0.5):
        ax.add_patch(FancyBboxPatch((cx, cy - r_outer - 0.014), cap_w, 2*(r_outer + 0.014),
                                    boxstyle="round,pad=0.0,rounding_size=0.008",
                                    fc="#EFEFED", ec=SLATE, lw=0.85, zorder=4.2))

    g_x0, g_w = x0 + L*0.20, L*0.60
    ax.add_patch(Rectangle((g_x0, cy - r_outer), g_w, 2*r_outer,
                           fc=SLATE, ec=INK, lw=0.75, zorder=2.5))
    ax.add_patch(Rectangle((x0, cy - r_bar), L, 2*r_bar,
                           fc=BARRIER, ec=INK, lw=0.75, zorder=3.0))
    ax.add_patch(Rectangle((x0, cy - r_gap), L, 2*r_gap,
                           fc="#F6F8F7", ec=INK, lw=0.65, zorder=3.2))

    for side in (-1, 1):
        y_mid = cy + side * (r_rod + r_gap) / 2
        half_span = (r_gap - r_rod) * 0.44
        ax.add_patch(Rectangle((g_x0 + 0.005, y_mid - half_span), g_w - 0.010, 2*half_span,
                               fc="#7AA5B8", ec="none", alpha=0.22, zorder=3.4))
        ax.add_patch(Rectangle((g_x0 + 0.008, y_mid - half_span*0.55), g_w - 0.016, 1.1*half_span,
                               fc="#A7CFE0", ec="none", alpha=0.28, zorder=3.5))

    ax.add_patch(Rectangle((x0 - 0.036, cy - r_rod), L + 0.042, 2*r_rod,
                           fc=INK, ec=INK, lw=0.6, zorder=4.4))

    ax.text((x0 + x1)/2, cy + r_outer + 0.092, "Coaxial DBD reactor",
            ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=INK)
    ax.annotate("Outer ground", xy=(g_x0 + g_w*0.22, cy + r_outer),
                xytext=(x0 + L*0.02, cy + r_outer + 0.030),
                ha="left", va="bottom", fontsize=7.0, color=INK,
                arrowprops=dict(arrowstyle="-", color=INK, lw=0.7, shrinkA=1, shrinkB=0))
    ax.annotate("Dielectric barrier", xy=(x0 + L*0.85, cy + r_bar*0.92),
                xytext=(x0 + L*0.72, cy + r_outer + 0.030),
                ha="left", va="bottom", fontsize=7.0, color=INK,
                arrowprops=dict(arrowstyle="-", color=INK, lw=0.7, shrinkA=1, shrinkB=0))
    ax.text((x0 + x1)/2, cy + 0.028, "Gas gap & discharge zone",
            ha="center", va="center", fontsize=6.8, color=TEAL, fontweight="bold", zorder=5)
    ax.text((x0 + x1)/2, cy - 0.028, "Central HV rod",
            ha="center", va="center", fontsize=6.8, color=INK, zorder=5)

    return {
        "inlet_port": (x0, cy + r_outer + 0.014),
        "outlet_port": (x1, cy - r_outer - 0.014),
        "hv_terminal": (x0 - 0.036, cy),
        "ground_terminal": (g_x0 + g_w*0.5, cy - r_outer),
    }


def draw_ground_symbol(ax, cx, top_y):
    ax.plot([cx, cx], [top_y, top_y - 0.020], color=INK, lw=1.0, zorder=3)
    for dy, span in ((0.020, 0.032), (0.030, 0.020), (0.040, 0.009)):
        ax.plot([cx - span/2, cx + span/2], [top_y - dy, top_y - dy], color=INK, lw=1.0, zorder=3)


def draw_figs1(destination):
    plt.rcParams.update({
        "font.family": "Arial", "font.size": 8.5, "pdf.fonttype": 42, "svg.fonttype": "none",
        "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold", "text.color": INK,
    })
    fig = plt.figure(figsize=(7.15, 4.05), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 1), ylim=(0, 1))
    ax.set_axis_off()

    # Region headers positioned in wire-free zones
    ax.text(0.024, 0.968, "Gas delivery & analysis train", ha="left", va="top",
            fontsize=8.6, fontweight="bold", color=TEAL)
    ax.text(0.024, 0.042, "Electrical excitation & measurement circuit", ha="left", va="bottom",
            fontsize=8.6, fontweight="bold", color="#856257")

    # 1. Gas cylinder -> MFC -> Inlet flowmeter -> Reactor
    draw_cylinder(ax, 0.062, 0.56, 0.068, 0.34)
    rounded_box(ax, 0.132, 0.780, 0.092, 0.105, "MFC", "Mass flow\ncontroller",
                fc="#EFF4F3", ec=TEAL, title_size=8.2, sub_size=6.5)
    draw_flowmeter(ax, 0.272, 0.748, 0.034, 0.150, "Soap-film\nflowmeter\n(inlet)", cap_pos="right")

    ax.plot([0.096, 0.132], [0.832, 0.832], color=GAS_LINE, lw=1.2, zorder=2)
    flow_arrow(ax, 0.112, 0.832, 0.131, 0.832)
    ax.plot([0.224, 0.255], [0.832, 0.832], color=GAS_LINE, lw=1.2, zorder=2)
    ax.plot([0.272, 0.272], [0.898, 0.924], color=GAS_LINE, lw=1.2, zorder=2)
    ax.plot([0.272, 0.394], [0.924, 0.924], color=GAS_LINE, lw=1.2, zorder=2)

    pts = draw_reactor(ax, 0.404, 0.684, 0.66)
    ax.plot([0.394, 0.394], [0.924, pts["inlet_port"][1] + 0.025], color=GAS_LINE, lw=1.2, zorder=2)
    flow_arrow(ax, 0.394, pts["inlet_port"][1] + 0.025, 0.394, pts["inlet_port"][1])

    # 2. Reactor outlet -> Cold trap -> Outlet flowmeter -> GC
    ax.plot([0.684, 0.684], [pts["outlet_port"][1], 0.530], color=GAS_LINE, lw=1.2, zorder=2)
    ax.plot([0.684, 0.728], [0.530, 0.530], color=GAS_LINE, lw=1.2, zorder=2)
    flow_arrow(ax, 0.700, 0.530, 0.727, 0.530)

    draw_cold_trap(ax, 0.754, 0.455, 0.052, 0.135)
    ax.plot([0.780, 0.818], [0.530, 0.530], color=GAS_LINE, lw=1.2, zorder=2)

    ax.plot([0.818, 0.818], [0.530, 0.640], color=GAS_LINE, lw=1.2, zorder=2)
    draw_flowmeter(ax, 0.818, 0.640, 0.034, 0.132, "Soap-film\nflowmeter (outlet)", cap_pos="top")

    flow_arrow(ax, 0.818, 0.530, 0.860, 0.530)
    rounded_box(ax, 0.862, 0.455, 0.114, 0.150, "GC–TCD/FID", "Outlet gas\ncomposition",
                fc="#E8F0EE", ec=TEAL, title_size=8.4, sub_size=6.8)

    # 3. Electrical excitation and measurement circuit
    rounded_box(ax, 0.028, 0.125, 0.124, 0.160, "AC HV\npower supply", "7.5–9.5 kHz AC",
                fc="#F6EFEA", ec="#B89B8F", title_size=8.1, sub_size=6.7)

    # HV lead emerges from right of AC supply at x=0.152, goes up at x=0.164 to cy=0.66
    ax.plot([0.152, 0.164, 0.164, pts["hv_terminal"][0]],
            [0.245, 0.245, pts["hv_terminal"][1], pts["hv_terminal"][1]],
            color=HV_LINE, lw=1.35, zorder=2)

    hv_tap_x = 0.218
    ax.add_patch(Circle((hv_tap_x, pts["hv_terminal"][1]), 0.0055, fc=HV_LINE, ec="none", zorder=5))
    ax.plot([hv_tap_x, hv_tap_x], [pts["hv_terminal"][1], 0.340], color=HV_LINE, lw=1.1, zorder=2)
    rounded_box(ax, 0.176, 0.260, 0.084, 0.080, "HV probe", "Voltage $V(t)$",
                fc="#FAF3EE", ec=HV_LINE, title_size=7.5, sub_size=6.5)

    rounded_box(ax, 0.292, 0.155, 0.148, 0.150, "Oscilloscope", "$V(t)$, $Q(t)$ waveforms",
                fc="#EDF2F4", ec=SLATE, title_size=8.4, sub_size=6.8)
    ax.plot([0.218, 0.218, 0.292], [0.260, 0.215, 0.215], color=HV_LINE, lw=1.0, zorder=2)
    flow_arrow(ax, 0.270, 0.215, 0.291, 0.215, color=HV_LINE, lw=1.0)

    gx = pts["ground_terminal"][0]
    ax.plot([gx, gx], [pts["ground_terminal"][1], 0.345], color=INK, lw=1.15, zorder=2)
    cap_y_top, cap_y_bot = 0.345, 0.320
    ax.plot([gx - 0.022, gx + 0.022], [cap_y_top, cap_y_top], color=INK, lw=1.8, zorder=3)
    ax.plot([gx - 0.022, gx + 0.022], [cap_y_bot, cap_y_bot], color=INK, lw=1.8, zorder=3)
    ax.plot([gx, gx], [cap_y_bot, 0.090], color=INK, lw=1.15, zorder=2)
    ax.text(gx + 0.028, (cap_y_top + cap_y_bot)/2, "Measuring capacitor\n(470 nF)",
            ha="left", va="center", fontsize=7.2, color=INK, linespacing=1.1)

    ax.add_patch(Circle((gx, 0.395), 0.0055, fc=INK, ec="none", zorder=5))
    ax.plot([gx, 0.462, 0.462, 0.440], [0.395, 0.395, 0.230, 0.230], color=SLATE, lw=1.0, zorder=2)
    rounded_box(ax, 0.408, 0.362, 0.095, 0.066, "LV probe", "Charge $Q(t)$",
                fc="#EFF3F4", ec=SLATE, title_size=7.4, sub_size=6.5)

    ax.add_patch(Circle((gx, 0.195), 0.018, fc="none", ec=TEAL, lw=1.2, zorder=3.5))
    ax.text(gx + 0.026, 0.195, "Current probe", ha="left", va="center",
            fontsize=7.3, fontweight="bold", color=TEAL)

    ax.plot([0.090, 0.090, gx], [0.125, 0.090, 0.090], color=INK, lw=1.0, zorder=2)
    ax.plot([0.366, 0.366], [0.155, 0.090], color=INK, lw=1.0, zorder=2)
    draw_ground_symbol(ax, gx, 0.090)

    destination.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(destination / f"FigS1.{ext}", dpi=600, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    draw_figs1(args.output)


if __name__ == "__main__":
    main()

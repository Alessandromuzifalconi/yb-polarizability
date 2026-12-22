"""Drawing the measured points of the measurements table on a matplotlib axis."""
from .inputs import select

# Marker of a measurement, chosen from the beginning of its `source`: circles for our experiment, as in the paper
MARKER_BY_SOURCE = (("this work", "o"), ("Abdel Karim", "o"), ("Muzi Falconi", "o"),
                    ("Ma et al.", "d"), ("S. Ma", "d"), ("Saskin", "d"),
                    ("Norcia", "^"), ("Höhn", "v"), ("Lis", "s"), ("Yokoyama", "h"))
MARKERSIZE = {"o": 4, "d": 5, "^": 5.2, "v": 5.2, "s": 4, "h": 5}


def marker_of(row):
    """Marker used for a measurement: see MARKER_BY_SOURCE."""
    for start, marker in MARKER_BY_SOURCE:
        if row['source'].startswith(start):
            return marker
    raise KeyError(f"no marker defined for the source {row['source']!r}: add it to plotting.MARKER_BY_SOURCE")


def plot_measurements(ax, measurements, x = 'wavelength_nm', y = 'value_corrected', color = None, marker = None, markersize = None, **selection):
    """
    Draw the measurements selected by column values (see inputs.select) as open markers.

    marker, markersize: None (default): chosen from the source of each measurement (MARKER_BY_SOURCE, MARKERSIZE).

    x, y:  columns used as coordinates. Defaults: value (after the trap-depth correction) against wavelength, with its
           total uncertainty as error bar. For the angle-tuning panels use x = 'theta_deg'; for a magic condition in a
           wavelength-angle map use x = 'theta_deg', y = 'wavelength_nm'.
    A selection that matches no measurement is an error: a mistyped value must not silently remove a point.
    """
    rows = select(measurements, **selection)
    if not rows:
        raise LookupError(f'no measurement matches {selection}')
    for row in rows:
        yerr = row['uncertainty'] if (y == 'value_corrected' and row['uncertainty'] > 0) else None
        row_marker = marker_of(row) if marker is None else marker
        row_size = MARKERSIZE.get(row_marker, 4) if markersize is None else markersize
        ax.errorbar(row[x], row[y], yerr = yerr, color = color, marker = row_marker, markersize = row_size, markerfacecolor = 'w', linestyle = '')
    return rows

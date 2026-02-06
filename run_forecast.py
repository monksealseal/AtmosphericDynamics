#!/usr/bin/env python3
"""
Run ECMWF's aifs-ens-v1 data-driven ensemble weather forecast.

Retrieves initial conditions from ECMWF Open Data, runs the AIFS model
inference, and optionally plots the final forecast state.

Usage:
    python run_forecast.py                      # default 120h forecast on GPU
    python run_forecast.py --lead-time 48       # 48h forecast
    python run_forecast.py --device cpu         # run on CPU
    python run_forecast.py --plot msl           # plot mean sea level pressure
    python run_forecast.py --ensemble-number 5  # use perturbed IC member 5
"""

import argparse
import datetime
import sys
from collections import defaultdict

import numpy as np
import earthkit.data as ekd
import earthkit.regrid as ekr
from anemoi.inference.runners.simple import SimpleRunner
from anemoi.inference.outputs.printer import print_state
from ecmwf.opendata import Client as OpendataClient

# ---------------------------------------------------------------------------
# Parameter definitions
# ---------------------------------------------------------------------------
PARAM_SFC = ["10u", "10v", "2d", "2t", "msl", "skt", "sp", "tcw"]
PARAM_SFC_FC = ["lsm", "z", "slor", "sdor"]
PARAM_SOIL = ["sot"]
PARAM_PL = ["gh", "t", "u", "v", "w", "q"]
LEVELS = [1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100, 50]
SOIL_LEVELS = [1, 2]

SOIL_RENAME = {
    "sot_1": "stl1",
    "sot_2": "stl2",
    "vsw_1": "swvl1",
    "vsw_2": "swvl2",
}

CHECKPOINT = {"huggingface": "ecmwf/aifs-ens-1.0"}


def get_open_data(date, param, levelist=None, number=None):
    """Retrieve fields from ECMWF Open Data for the given date and 6 h prior."""
    levelist = levelist or []
    fields = defaultdict(list)

    for d in [date - datetime.timedelta(hours=6), date]:
        kwargs = dict(date=d, param=param, levelist=levelist)
        if number is not None:
            kwargs.update(number=[number], stream="enfo")

        try:
            data = ekd.from_source("ecmwf-open-data", **kwargs)
        except Exception as exc:
            print(f"[ERROR] Failed to retrieve data for {d}: {exc}", file=sys.stderr)
            raise

        for f in data:
            assert f.to_numpy().shape == (721, 1440), (
                f"Unexpected grid shape {f.to_numpy().shape}"
            )
            values = np.roll(f.to_numpy(), -f.shape[1] // 2, axis=1)
            values = ekr.interpolate(values, {"grid": (0.25, 0.25)}, {"grid": "N320"})
            name = (
                f"{f.metadata('param')}_{f.metadata('levelist')}"
                if levelist
                else f.metadata("param")
            )
            fields[name].append(values)

    for param_name, values in fields.items():
        fields[param_name] = np.stack(values)

    return fields


def retrieve_initial_conditions(date, number=None):
    """Download and assemble all initial-condition fields."""
    print(f"Retrieving initial conditions for {date} ...")
    fields = {}

    print("  Surface fields ...")
    fields.update(get_open_data(date, param=PARAM_SFC, number=number))

    print("  Constant surface fields ...")
    fields.update(get_open_data(date, param=PARAM_SFC_FC))

    print("  Soil fields ...")
    soil = get_open_data(date, param=PARAM_SOIL, levelist=SOIL_LEVELS, number=number)
    for k, v in soil.items():
        fields[SOIL_RENAME[k]] = v

    print("  Pressure-level fields ...")
    fields.update(get_open_data(date, param=PARAM_PL, levelist=LEVELS, number=number))

    # Convert geopotential height to geopotential
    for level in LEVELS:
        gh = fields.pop(f"gh_{level}")
        fields[f"z_{level}"] = gh * 9.80665

    return fields


def run_forecast(lead_time=120, device="cuda", number=None):
    """Run the full forecast pipeline and return the final state."""
    date = OpendataClient("ecmwf").latest()
    print(f"Latest available date: {date}")

    fields = retrieve_initial_conditions(date, number=number)
    input_state = dict(date=date, fields=fields)

    print(f"Loading model on {device} ...")
    runner = SimpleRunner(CHECKPOINT, device=device)

    print(f"Running {lead_time}h forecast ...")
    state = None
    for state in runner.run(input_state=input_state, lead_time=lead_time):
        print_state(state)

    print("Forecast complete.")
    return state


def plot_field(state, field_name="msl"):
    """Plot a field from the final forecast state on a global map."""
    import matplotlib.pyplot as plt
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    import matplotlib.tri as tri

    def fix_lons(lons):
        return np.where(lons > 180, lons - 360, lons)

    latitudes = state["latitudes"]
    longitudes = state["longitudes"]

    if field_name not in state["fields"]:
        available = ", ".join(sorted(state["fields"].keys()))
        print(f"Field '{field_name}' not found. Available: {available}", file=sys.stderr)
        return

    values = state["fields"][field_name]

    fig, ax = plt.subplots(figsize=(11, 6), subplot_kw={"projection": ccrs.PlateCarree()})
    ax.coastlines()
    ax.add_feature(cfeature.BORDERS, linestyle=":")

    triangulation = tri.Triangulation(fix_lons(longitudes), latitudes)
    contour = ax.tricontourf(
        triangulation, values, levels=20, transform=ccrs.PlateCarree(), cmap="RdBu"
    )
    fig.colorbar(contour, ax=ax, orientation="vertical", shrink=0.7, label=field_name)
    plt.title(f"{field_name} at {state['date']}")
    plt.tight_layout()
    plt.savefig(f"forecast_{field_name}.png", dpi=150)
    print(f"Saved forecast_{field_name}.png")
    plt.show()


def main():
    parser = argparse.ArgumentParser(
        description="Run ECMWF AIFS-ENS v1 weather forecast"
    )
    parser.add_argument(
        "--lead-time",
        type=int,
        default=120,
        help="Forecast lead time in hours (default: 120)",
    )
    parser.add_argument(
        "--device",
        default="cuda",
        choices=["cuda", "cpu"],
        help="Device for model inference (default: cuda)",
    )
    parser.add_argument(
        "--ensemble-number",
        type=int,
        default=None,
        help="Ensemble perturbation number (1-50). Default: control member.",
    )
    parser.add_argument(
        "--plot",
        type=str,
        default=None,
        metavar="FIELD",
        help="Plot a forecast field (e.g. msl, 2t, 10u)",
    )
    args = parser.parse_args()

    state = run_forecast(
        lead_time=args.lead_time,
        device=args.device,
        number=args.ensemble_number,
    )

    if args.plot and state is not None:
        plot_field(state, field_name=args.plot)


if __name__ == "__main__":
    main()

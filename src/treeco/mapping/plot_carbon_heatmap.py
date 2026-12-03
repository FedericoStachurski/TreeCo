#!/usr/bin/env python3
"""Export a PNG heatmap of estimated annual sequestration of recorded trees.

Uses the entry-level TreeCo V2 CSV; does not rerun ML or Monte Carlo.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, Normalize, LogNorm, PowerNorm
from matplotlib import patheffects
from matplotlib.ticker import FuncFormatter, MaxNLocator, NullLocator
from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar
import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.ndimage import gaussian_filter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--csv', required=True, type=Path)
    parser.add_argument('--outdir', type=Path, default=Path('outputs/carbon_heatmap'))
    parser.add_argument('--bandwidth-m', type=float, default=500,
                        help='Gaussian smoothing standard deviation in metres')
    parser.add_argument('--grid-m', type=float, default=100,
                        help='Grid cell side length in metres')
    parser.add_argument('--metric', choices=['C', 'CO2'], default='C')
    parser.add_argument('--show-points', action='store_true',
                        help='Overlay the original locations of tree entries used in the density calculation')
    parser.add_argument('--point-size', type=float, default=6.0,
                        help='Marker area in typographic points squared (default: 6)')
    parser.add_argument('--point-alpha', type=float, default=0.65,
                        help='Marker opacity (default: 0.65)')
    parser.add_argument('--no-basemap', action='store_true')
    parser.add_argument('--dpi', type=int, default=600)
    parser.add_argument('--tile-zoom', type=int, default=14,
                        help='OSM tile zoom (default: 14); use a tight view for higher zooms')
    parser.add_argument('--scale', choices=['linear', 'log', 'sqrt'], default='linear',
                        help='Colour normalisation only; does not change the density calculation')
    parser.add_argument('--vmin', type=float, default=None,
                        help='Minimum visible density (t/km²/year); default 0 for linear/sqrt, 0.01 for log')
    parser.add_argument('--bbox', type=float, nargs=4,
                        metavar=('WEST', 'SOUTH', 'EAST', 'NORTH'),
                        default=(-4.65, 55.65, -3.95, 56.05),
                        help='Glasgow-area bounding box in WGS84 degrees; not an administrative boundary')
    parser.add_argument('--view-bbox', type=float, nargs=4,
                        metavar=('WEST', 'SOUTH', 'EAST', 'NORTH'),
                        default=(-4.43, 55.80, -4.08, 55.94),
                        help='Display extent only, in WGS84 degrees; does not filter input observations')
    args = parser.parse_args()
    if not (np.isfinite(args.grid_m) and np.isfinite(args.bandwidth_m)
            and 0 < args.grid_m <= args.bandwidth_m):
        parser.error('Require 0 < grid-m <= bandwidth-m, both finite.')

    if not np.isfinite(args.point_size) or args.point_size <= 0:
        parser.error('--point-size must be finite and positive.')
    if not np.isfinite(args.point_alpha) or not 0 <= args.point_alpha <= 1:
        parser.error('--point-alpha must be between 0 and 1.')

    if not 72 <= args.dpi <= 1200:
        parser.error('--dpi must be between 72 and 1200.')
    if not 0 <= args.tile_zoom <= 16:
        parser.error('--tile-zoom must be between 0 and 16.')
    if args.vmin is None:
        args.vmin = 0.01 if args.scale == 'log' else 0.0
    if not np.isfinite(args.vmin) or args.vmin < 0:
        parser.error('--vmin must be finite and nonnegative.')
    if args.scale == 'log' and args.vmin <= 0:
        parser.error('--scale log requires --vmin > 0.')

    field = ('CARBON_SEQUESTERED_KG_YR' if args.metric == 'C'
             else 'CO2_SEQUESTERED_KG_YR')
    unit = 'C' if args.metric == 'C' else 'CO₂'
    df = pd.read_csv(args.csv, dtype={'ID': 'string'}, low_memory=False)
    required = {'ID', 'LATITUDE', 'LONGITUDE', field}
    if not required.issubset(df.columns):
        raise ValueError(f'Missing CSV columns: {sorted(required - set(df.columns))}')
    for col in ['LATITUDE', 'LONGITUDE', field]:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    west, south, east, north = args.bbox
    if not (-9 <= west < east <= 3 and 49 <= south < north <= 61):
        parser.error('--bbox must be ordered WEST SOUTH EAST NORTH within the UK coordinate guard.')
    vw, vs, ve, vn = args.view_bbox
    if not (-9 <= vw < ve <= 3 and 49 <= vs < vn <= 61):
        parser.error('--view-bbox must be ordered WEST SOUTH EAST NORTH within the UK coordinate guard.')
    has_estimate = np.isfinite(df[field])
    valid_coords = (np.isfinite(df['LATITUDE']) & np.isfinite(df['LONGITUDE'])
                    & df['LATITUDE'].between(-90, 90)
                    & df['LONGITUDE'].between(-180, 180))
    in_region = (valid_coords & df['LATITUDE'].between(south, north)
                 & df['LONGITUDE'].between(west, east))
    points = df.loc[has_estimate & in_region].copy()
    excluded = df.loc[has_estimate & ~in_region,
                      ['ID', 'LATITUDE', 'LONGITUDE', field]].copy()
    excluded['REASON'] = np.where(valid_coords.loc[excluded.index],
                                  'outside_selected_region', 'invalid_coordinates')
    args.outdir.mkdir(parents=True, exist_ok=True)
    report = args.outdir / f'excluded_coordinates_{args.metric}.csv'
    excluded.to_csv(report, index=False)
    print(f'[REGION] WGS84 bbox: {west}, {south}, {east}, {north}')
    print(f'[REGION] Missing/nonfinite sequestration: {int((~has_estimate).sum()):,} rows')
    print(f'[REGION] Excluded entries with sequestration estimates: {len(excluded):,}')
    print(f'[REGION] Excluded sequestration (signed sum): {excluded[field].sum()/1000:,.3f} t {unit}/year')
    if not excluded.empty:
        print(excluded.head(20).to_string(index=False))
        print(f'[REGION] Full exclusion report: {report}')
    if points.empty:
        raise ValueError('No rows with valid coordinates and sequestration estimates inside the selected region.')
    if points['ID'].isna().any() or points['ID'].duplicated().any():
        raise ValueError('Expected one row per nonmissing ID. Use the entry-level CSV.')
    if (points[field] < 0).any():
        raise ValueError('Negative sequestration estimates found inside the region. Review before mapping a nonnegative density.')
    if points[field].sum() <= 0:
        raise ValueError('Total mapped sequestration must be positive.')

    transform = Transformer.from_crs('EPSG:4326', 'EPSG:27700', always_xy=True)
    x, y = transform.transform(points['LONGITUDE'].to_numpy(), points['LATITUDE'].to_numpy())
    x, y = np.asarray(x), np.asarray(y)
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError('Coordinate transformation returned nonfinite positions.')
    step = args.grid_m
    sigma = args.bandwidth_m / step
    # Padding ensures the Gaussian kernel is not clipped at the grid boundary.
    pad = 4 * args.bandwidth_m + step
    def edges(v):
        lo = np.floor((v.min() - pad) / step) * step
        hi = np.ceil((v.max() + pad) / step) * step
        n = int(round((hi - lo) / step))
        return lo, hi, n
    xmin, xmax, nx = edges(x)
    ymin, ymax, ny = edges(y)
    if nx * ny > 5_000_000:
        raise ValueError('Grid too large: check geographic outliers or increase --grid-m.')
    xe = np.linspace(xmin, xmax, nx+1)
    ye = np.linspace(ymin, ymax, ny+1)
    weighted, _, _ = np.histogram2d(y, x, bins=[ye, xe], weights=points[field].to_numpy())
    smooth = gaussian_filter(weighted, sigma=sigma, mode='constant', truncate=3.0)
    # kg/year per grid cell -> tonnes/year per square kilometre
    density = smooth / 1000.0 / (step / 1000.0)**2
    total_t = points[field].sum()/1000.0
    if not np.isclose(smooth.sum()/1000.0, total_t, rtol=1e-8):
        raise RuntimeError('Unexpected loss of mass during spatial smoothing.')
    # Crop only the displayed figure, not the data or the Gaussian convolution.
    vxmin, vymin, vxmax, vymax = transform.transform_bounds(vw, vs, ve, vn, densify_pts=21)
    if vxmax <= xmin or vxmin >= xmax or vymax <= ymin or vymin >= ymax:
        raise ValueError('Display extent does not overlap the calculated density grid.')
    print(f'[VIEW] WGS84 bbox: {vw}, {vs}, {ve}, {vn} (display only)')
    fig, ax = plt.subplots(figsize=(11, 8), layout='constrained')
    ax.set_xlim(vxmin, vxmax)
    ax.set_ylim(vymin, vymax)
    ax.set_aspect('equal')
    ax.set_facecolor('#f1f1f1')
    has_basemap = False
    if not args.no_basemap:
        try:
            import contextily as ctx
            # Explicit standard OSM raster URL, not the CARTO commercial service.
            # Contextily >= 1.7 supports an identifying User-Agent header.
            ctx.add_basemap(
                ax,
                source='https://tile.openstreetmap.org/{z}/{x}/{y}.png',
                headers={'User-Agent': 'TreeCo-GALLANT-Research-Heatmap/1.0'},
                zoom=args.tile_zoom,
                crs='EPSG:27700', reset_extent=True, zorder=0,
                attribution=False,
            )
            base = ax.images[-1]
            base.set_interpolation("bilinear")
            print(f"[BASEMAP] Zoom {args.tile_zoom}; raster shape: {base.get_array().shape}")
            # Convert the downloaded raster to a muted grayscale basemap.
            data = np.asarray(base.get_array())
            if data.ndim == 3 and data.shape[-1] >= 3:
                rgb = data[..., :3].astype(float)
                if np.issubdtype(data.dtype, np.integer):
                    rgb /= np.iinfo(data.dtype).max
                gray = np.clip((rgb @ np.array([.2126, .7152, .0722])) * .88 + .12, 0, 1)
                base.set_data(np.repeat(gray[..., None], 3, axis=-1))
            has_basemap = True
            ax.text(.99, .012, '© OpenStreetMap contributors | openstreetmap.org/copyright',
                    transform=ax.transAxes, ha='right', va='bottom', fontsize=7,
                    bbox=dict(facecolor='white', edgecolor='none', alpha=.9, pad=2),
                    zorder=6)
        except Exception as exc:
            plt.close(fig)
            raise RuntimeError(
                'OpenStreetMap basemap could not be retrieved. '
                'Check network access and contextily >= 1.7, or explicitly use '
                '--no-basemap to produce a coordinate-only PNG.'
            ) from exc
    # Green colour mapping; retain density in physical units.
    peak = float(density.max())
    if args.vmin >= peak:
        raise ValueError(f'--vmin ({args.vmin:g}) must be below peak density ({peak:g}).')
    levels = np.linspace(0, 1, 1024)
    rgba = plt.get_cmap('Greens')(.12 + .88 * levels)
    # Fade low densities; keep the basemap visible even at hotspots.
    rgba[:, 3] = .76 * levels**.7
    cmap = ListedColormap(rgba, name='sequestration_density_green')
    cmap.set_bad(alpha=0)
    density_plot = np.ma.masked_less_equal(density, args.vmin)
    if args.scale == 'log':
        norm = LogNorm(vmin=args.vmin, vmax=peak)
    elif args.scale == 'sqrt':
        norm = PowerNorm(gamma=0.5, vmin=args.vmin, vmax=peak)
    else:
        norm = Normalize(vmin=args.vmin, vmax=peak)
    im = ax.imshow(density_plot, origin='lower', extent=[xmin,xmax,ymin,ymax],
                   cmap=cmap, norm=norm,
                   interpolation='bilinear', zorder=2)
    ax.set_xlim(vxmin, vxmax)
    ax.set_ylim(vymin, vymax)
    if args.show_points:
        # Same filtered entry-level observations and projected positions as the KDE.
        # Limit only the displayed markers to the figure extent, not the KDE input.
        visible = ((x >= vxmin) & (x <= vxmax)
                   & (y >= vymin) & (y <= vymax))
        ax.scatter(x[visible], y[visible], s=args.point_size,
                   marker='o', c='#20332a', edgecolors='white',
                   linewidths=0.35, alpha=args.point_alpha,
                   zorder=3, clip_on=True)
        print(f'[POINTS] {int(visible.sum()):,} of {len(points):,} tree entries visible')
    bar = fig.colorbar(im, ax=ax, shrink=.85, pad=.025)
    bar.set_label(f'Estimated sequestration density (t {unit} km⁻² yr⁻¹)', fontsize=12)
    if args.scale == 'log':
        lo, hi = np.log10([args.vmin, peak])
        ticks = np.array([m * 10.0**k
                          for k in range(int(np.floor(lo)), int(np.ceil(hi)) + 1)
                          for m in (1, 3)])
        ticks = ticks[(ticks >= args.vmin) & (ticks <= peak)]
        if len(ticks) < 3 or len(ticks) > 9:
            ticks = np.geomspace(args.vmin, peak, 6)
    else:
        ticks = MaxNLocator(nbins=6).tick_values(args.vmin, peak)
        ticks = ticks[(ticks >= args.vmin) & (ticks <= peak)]
        if args.scale == 'sqrt':
            ticks = norm.inverse(np.linspace(0, 1, 6))
        elif len(ticks) < 3:
            ticks = np.linspace(args.vmin, peak, 5)
    bar.set_ticks(ticks)
    bar.ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f'{x:.4g}'))
    bar.ax.yaxis.set_minor_locator(NullLocator())
    bar.ax.tick_params(labelsize=11)
    print(f'[COLOUR] {args.scale} scale: {args.vmin:g} to {peak:g}; ticks: {ticks}')
    # Label the approximate city centre ABOVE the density overlay, rather
    # than relying on the small labels baked into high-zoom raster tiles.
    gx, gy = transform.transform(-4.2518, 55.8642)
    if vxmin <= gx <= vxmax and vymin <= gy <= vymax:
        ax.text(gx, gy, 'Glasgow', ha='center', va='center',
                fontsize=18, fontweight='bold', color='#303030', zorder=4,
                path_effects=[patheffects.withStroke(linewidth=3.5, foreground='white')],
                clip_on=True)
    # Scale is in British National Grid metres.
    target_km = (vxmax-vxmin)/5000
    magnitude = 10**np.floor(np.log10(target_km))
    scale_km = max(v for v in (magnitude, 2*magnitude, 5*magnitude) if v <= target_km)
    scale = AnchoredSizeBar(ax.transData, scale_km*1000, f'{scale_km:g} km',
                           'lower left', pad=.5, color='black', frameon=True,
                           size_vertical=(vymax-vymin)*.002)
    scale.set_zorder(5)
    ax.add_artist(scale)
    if has_basemap:
        ax.set_axis_off()
    else:
        ax.set_xlabel('British National Grid easting (m)')
        ax.set_ylabel('British National Grid northing (m)')
        ax.ticklabel_format(style='plain', useOffset=False)
    args.outdir.mkdir(parents=True, exist_ok=True)
    name = f'glasgow_sequestration_heatmap_{args.metric}_{args.bandwidth_m:g}m_green'
    if args.scale != 'linear':
        name += f'_{args.scale}'
    if args.show_points:
        name += '_points'
    path = args.outdir / f'{name}.png'
    fig.savefig(path, dpi=args.dpi, bbox_inches='tight', pad_inches=.06, facecolor='white')
    print(f'Saved: {path}')
    plt.close(fig)
    print(f'Valid mapped entries: {len(points):,}/{len(df):,}')
    print(f'Total mapped sequestration: {total_t:,.3f} t {unit}/year')
    print(f'Integrated smoothed density: {smooth.sum()/1000:,.3f} t {unit}/year')
    print(f'Peak density: {density.max():,.3f} t {unit}/km²/year')


if __name__ == '__main__':
    main()

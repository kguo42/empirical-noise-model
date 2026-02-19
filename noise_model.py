import pickle
import warnings
import numpy as np
from astropy.io import fits
from astropy.stats import sigma_clipped_stats
from photutils.aperture import CircularAperture, aperture_photometry
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ─────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────
PIXEL_SCALE = 0.03  # arcsec/pixel
img_dir =  '.' # your image dir
filter_list = [
    'f435w', 'f606w', 'f814w',
    'f090w', 'f115w', 'f150w', 'f200w',
    'f277w', 'f356w', 'f410m', 'f444w',
]

DIAMETERS_ARCSEC = np.linspace(0.1, 3.0, 30)
DIAMETERS_PIX    = DIAMETERS_ARCSEC / PIXEL_SCALE
RADII_PIX        = DIAMETERS_PIX / 2.0

# ─────────────────────────────────────────
# LOAD IMAGES
# Change based on your file naming convention
# ─────────────────────────────────────────
def load_images(filter_input):
    prefix = 'ceers_acs' if filter_input in ['f435w', 'f606w', 'f814w'] else 'ceers_nrc'
    sci = fits.getdata(f'{img_dir}{prefix}_{filter_input}_sci.fits').astype(float)
    err = fits.getdata(f'{img_dir}{prefix}_{filter_input}_err.fits').astype(float)
    seg = fits.getdata(f'{img_dir}segmap_ceers_v0.91.fits').astype(float)
    return sci, err, seg

# ─────────────────────────────────────────
# SIGMA1: pixel-to-pixel noise
# ─────────────────────────────────────────
def return_sigma1(sci, err, seg):
    non_object_mask = (seg == 0) & (err > 0) & np.isfinite(sci) & np.isfinite(err)
    _, _, sigma1 = sigma_clipped_stats(sci[non_object_mask], sigma=3.0)
    print(f"sigma1 = {sigma1:.6f}")
    return sigma1

# ─────────────────────────────────────────
# NOISE MODEL — top-level so all functions can access it
# σ_N = σ1 * (α * N^γ + β * N^δ)
# Mentioned in Finkelstein +2024 in section 2.2.3 Flux uncertainties, and used in the fitting below.
# https://iopscience.iop.org/article/10.3847/2041-8213/ad4495/pdf
# ─────────────────────────────────────────
def noise_model(N, sigma1, alpha, gamma, beta, delta):
    return sigma1 * (alpha * N**gamma + beta * N**delta)

# ─────────────────────────────────────────
# CIRCULAR FOOTPRINT CHECK
# Returns True if the full aperture disk at (x, y) is clean
# ─────────────────────────────────────────
def _aperture_footprint_is_clean(x, y, radius, err, seg):
    """Check every pixel inside the circular aperture footprint."""
    ny, nx = seg.shape
    r = int(np.ceil(radius))
    ys, xs = np.mgrid[y - r : y + r + 1, x - r : x + r + 1]

    # Clip to image bounds
    in_bounds = (xs >= 0) & (xs < nx) & (ys >= 0) & (ys < ny)
    xs, ys = xs[in_bounds], ys[in_bounds]

    # Keep only pixels inside the circle
    inside = (xs - x)**2 + (ys - y)**2 <= radius**2
    xs, ys = xs[inside], ys[inside]

    if len(xs) == 0:
        return False

    # Reject if any pixel is in a source or has bad err
    if np.any(seg[ys, xs] > 0):
        return False
    if np.any(err[ys, xs] <= 0) or np.any(~np.isfinite(err[ys, xs])):
        return False

    return True

# ─────────────────────────────────────────
# PLACE RANDOM EMPTY APERTURES
# ─────────────────────────────────────────
def get_valid_positions(
    n_apertures, radius_pix, rng, sci, err, seg,
    existing_positions=None, max_attempts=1_000_000
):
    """
    Randomly place non-overlapping apertures in empty sky regions.

    Parameters
    ----------
    n_apertures      : int   – number of apertures requested
    radius_pix       : float – aperture radius in pixels
    rng              : numpy Generator
    sci, err, seg    : 2-D arrays
    existing_positions : list of (x, y) – positions already placed in a
                         previous call; new apertures will not overlap these
    max_attempts     : int   – bail-out limit

    Returns
    -------
    positions : list of (x, y) tuples
    """
    if existing_positions is None:
        existing_positions = []

    ny, nx = sci.shape
    positions = []
    all_positions = list(existing_positions)   # combined old + new, for overlap checks
    attempts = 0
    pad = int(np.ceil(radius_pix)) + 1

    while len(positions) < n_apertures and attempts < max_attempts:
        attempts += 1
        x = int(rng.integers(pad, nx - pad))
        y = int(rng.integers(pad, ny - pad))

        # ── Full-footprint validity check ──────────────────────────────
        if not _aperture_footprint_is_clean(x, y, radius_pix, err, seg):
            continue

        # ── No overlap with ANY previously placed aperture ─────────────
        # Separation threshold: sum of the two radii (using radius_pix as
        # a conservative proxy; if the existing apertures are smaller, this
        # is slightly over-conservative but always safe)
        too_close = any(
            np.hypot(x - px, y - py) < 2 * radius_pix
            for px, py in all_positions
        )
        if too_close:
            continue

        positions.append((x, y))
        all_positions.append((x, y))

    n_placed = len(positions)
    print(f"  Placed {n_placed} / {n_apertures} requested apertures "
          f"(after {attempts} attempts)")

    if n_placed < n_apertures:
        warnings.warn(
            f"Only {n_placed}/{n_apertures} apertures placed for "
            f"radius={radius_pix:.1f} px. "
            "Sky coverage may be too small or fill fraction too high. "
            "Downstream noise statistics may be biased.",
            RuntimeWarning, stacklevel=2
        )

    return positions

# ─────────────────────────────────────────
# DIAGNOSTIC: WHERE ARE THE APERTURES?
# One plot per filter, sampled so it stays readable
# ─────────────────────────────────────────
def plot_aperture_placement(
    sci, seg, small_positions, large_positions,
    small_radius_pix, large_radius_pix, filter_name
):
    """
    Show a quick-look image of the field with apertures overlaid.

    - Grey/white: science image (arcsinh stretch)
    - Red semi-transparent mask: segmentation map (sources)
    - Blue circles: small apertures
    - Orange circles: large apertures
    """
    fig, ax = plt.subplots(figsize=(10, 10))

    # Arcsinh stretch for display
    vmin = np.nanpercentile(sci, 1)
    vmax = np.nanpercentile(sci, 99)
    display = np.arcsinh((sci - vmin) / (vmax - vmin + 1e-30))
    ax.imshow(display, origin='lower', cmap='gray_r', interpolation='nearest')

    # Segmentation map overlay
    seg_mask = np.zeros((*seg.shape, 4))   # RGBA
    seg_mask[seg > 0] = [0.9, 0.1, 0.1, 0.35]
    ax.imshow(seg_mask, origin='lower', interpolation='nearest')

    # Draw apertures — limit to a readable number (≤ 200 each)
    def draw_apertures(positions, radius, color, label):
        sample = positions[:200]
        for i, (x, y) in enumerate(sample):
            circle = plt.Circle(
                (x, y), radius,
                edgecolor=color, facecolor='none', lw=0.8, alpha=0.7,
                label=label if i == 0 else None
            )
            ax.add_patch(circle)

    draw_apertures(small_positions, small_radius_pix, 'dodgerblue',
                   f'Small (r={small_radius_pix:.0f} px, N={len(small_positions)})')
    draw_apertures(large_positions, large_radius_pix, 'orange',
                   f'Large (r={large_radius_pix:.0f} px, N={len(large_positions)})')

    ax.set_title(
        f'Aperture placement — {filter_name}\n'
        f'Red = segmap, Blue = small aps., Orange = large aps.',
        fontsize=12
    )
    ax.legend(loc='upper right', fontsize=9, framealpha=0.8)
    ax.set_xlabel('x [px]')
    ax.set_ylabel('y [px]')
    plt.tight_layout()
    plt.savefig(f'aperture_placement_{filter_name}.png', dpi=120)
    plt.close()
    print(f"  Saved aperture_placement_{filter_name}.png")

# ─────────────────────────────────────────
# FIT NOISE MODEL FOR ONE FILTER
# ─────────────────────────────────────────
def return_noise_model(sci, err, seg, filter_name=''):
    sigma1 = return_sigma1(sci, err, seg)
    rng    = np.random.default_rng(42)

    small_radius = 0.75 / PIXEL_SCALE   # 0.75" → radius for 1.5" diameter
    large_radius = 1.50 / PIXEL_SCALE   # 1.5"  → radius for 3.0" diameter

    print("Placing small apertures (diameter < 1.5\")...")
    small_positions = get_valid_positions(
        3000, small_radius, rng, sci, err, seg
    )

    print("Placing large apertures (diameter up to 3\")...")
    # Pass small_positions so large apertures don't overlap them
    large_positions = get_valid_positions(
        500, large_radius, rng, sci, err, seg,
        existing_positions=small_positions
    )

    # ── Diagnostic placement plot ─────────────────────────────────────
    plot_aperture_placement(
        sci, seg,
        small_positions, large_positions,
        small_radius, large_radius,
        filter_name
    )

    positions_arr = np.array(small_positions + large_positions)

    print("Measuring fluxes in all aperture sizes...")
    noise_per_aperture = []

    for i, radius in enumerate(RADII_PIX):
        apertures = CircularAperture(positions_arr, r=radius)
        phot      = aperture_photometry(sci, apertures)
        fluxes    = np.array(phot['aperture_sum'])
        fluxes    = fluxes[np.isfinite(fluxes)]

        # 1σ noise via MAD × 1.48
        mad   = np.median(np.abs(fluxes - np.median(fluxes)))
        sigma = 1.48 * mad
        n_pix = np.pi * radius**2

        noise_per_aperture.append((n_pix, sigma))
        print(f"  {DIAMETERS_ARCSEC[i]:.2f}\" | N_pix={n_pix:.1f} | sigma={sigma:.6f}")

    noise_per_aperture = np.array(noise_per_aperture)
    N_arr     = noise_per_aperture[:, 0]
    sigma_arr = noise_per_aperture[:, 1]

    # Fix sigma1 during fit — only fit alpha, gamma, beta, delta
    def noise_model_fit(N, alpha, gamma, beta, delta):
        return noise_model(N, sigma1, alpha, gamma, beta, delta)

    p0     = [1.0, 0.5, 0.1, 1.0]
    bounds = ([0, 0, 0, 0], [np.inf, 2, np.inf, 2]) # Recommend to set one exponent on the order of 0.2-1 - The possion noise RMS should scale as N^0.5, so we expect one of the exponents to be around 0.5. Setting bounds helps guide the fit towards physically reasonable solutions and prevents it from diverging to unphysical values.
    popt, pcov = curve_fit(
        noise_model_fit, N_arr, sigma_arr,
        p0=p0, bounds=bounds, maxfev=10000
    )
    alpha_fit, gamma_fit, beta_fit, delta_fit = popt

    print(f"\nFitted parameters for {filter_name}:")
    print(f"  sigma1 = {sigma1:.6f}")
    print(f"  alpha  = {alpha_fit:.4f}, gamma = {gamma_fit:.4f}")
    print(f"  beta   = {beta_fit:.4f},  delta = {delta_fit:.4f}")

    # Diagnostic noise-curve plot
    N_plot     = np.linspace(N_arr.min(), N_arr.max(), 300)
    sigma_plot = noise_model_fit(N_plot, *popt)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(N_arr, sigma_arr, color='steelblue', label='Measured noise', zorder=3)
    ax.plot(N_plot, sigma_plot, color='tomato', lw=2, label='Fitted model')
    ax.set_xlabel('N pixels in aperture')
    ax.set_ylabel('1σ noise')
    ax.set_title(f'Empirical noise curve — {filter_name}')
    ax.legend()
    plt.tight_layout()
    plt.savefig(f'noise_curve_{filter_name}.png', dpi=150)
    plt.close()

    return sigma1, popt, pcov

# ─────────────────────────────────────────
# QUERY NOISE FOR A CUSTOM APERTURE
# ─────────────────────────────────────────
def get_noise_for_aperture(
    aperture_area_pix2, sigma1, popt,
    err=None, x_source=None, y_source=None
):
    """
    Get empirical noise for a custom aperture.

    Parameters
    ----------
    aperture_area_pix2 : float
        Area of your aperture in pixels (e.g. π*r² for circular,
        or actual pixel count for irregular shapes)
    sigma1 : float
        Pixel-to-pixel noise from return_sigma1()
    popt : array
        Fitted parameters (alpha, gamma, beta, delta) from return_noise_model()
    err : 2D array, optional
        Error image. Required for local scaling.
    x_source, y_source : float, optional
        Pixel position of the source for local noise scaling.

    Returns
    -------
    sigma_N : float
        Noise estimate for your aperture
    """
    sigma_N = noise_model(aperture_area_pix2, sigma1, *popt)

    if err is not None and x_source is not None and y_source is not None:
        local_err  = err[int(y_source), int(x_source)]
        median_err = np.nanmedian(err[err > 0])
        scale      = local_err / median_err
        sigma_N   *= scale
        print(f"  Local scale factor = {scale:.4f}")

    return sigma_N

# ─────────────────────────────────────────
# RUN FOR ALL FILTERS AND SAVE RESULTS
# ─────────────────────────────────────────
if __name__ == '__main__':
    results = {}

    for filt in filter_list:
        print(f"\n{'='*40}")
        print(f"Processing filter: {filt}")
        print(f"{'='*40}")
        sci, err, seg = load_images(filt)
        sigma1, popt, pcov = return_noise_model(sci, err, seg, filter_name=filt)
        results[filt] = {'sigma1': sigma1, 'popt': popt, 'pcov': pcov}

    with open('noise_model_results.pkl', 'wb') as f:
        pickle.dump(results, f)
    print("\nResults saved to noise_model_results.pkl")

    # ── To load results later ──────────────────────────
    # with open('noise_model_results.pkl', 'rb') as f:
    #     results = pickle.load(f)
    #
    # sigma1 = results['f444w']['sigma1']
    # popt   = results['f444w']['popt']
    #
    # ── To query noise for a custom aperture ──────────
    # noise = get_noise_for_aperture(
    #     aperture_area_pix2=150,
    #     sigma1=sigma1,
    #     popt=popt,
    #     err=err,           # optional, for local scaling
    #     x_source=512,      # optional
    #     y_source=301,      # optional
    # )
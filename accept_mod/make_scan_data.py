"""Build the scan database (housekeeping and data statistics per scan, feed and sideband).

Reads the filtered level2 files of all scans in the runlist and writes one file
`scan_data_<accept_data_id_string>_<field>.h5` per field to `accept_data_folder`.
The statistics computed are the keys of `stats_cut` in the `--accept_mod_params` file.
The data selection and split flags are made afterwards from this file by accept_mod.py.

Run with MPI, e.g.: mpirun -n 64 python -u -m mpi4py accept_mod/make_scan_data.py -p <param file>
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"  # one thread per MPI process; must be set before numpy loads
import sys
import importlib.util
import time
import warnings
from types import SimpleNamespace
import h5py
import numpy as np
import numpy.fft as fft
import scipy.stats as stats
from scipy.optimize import curve_fit
from astropy.time import Time
import astropy.coordinates as coord
import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.coordinates import solar_system_ephemeris, get_body, AltAz
import healpy as hp
from tqdm import tqdm
from mpi4py import MPI
from pixell import utils

# Masked data are NaN or zero, so these warnings are expected and not useful.
np.seterr(divide="ignore", invalid="ignore")
warnings.filterwarnings("ignore", message="Mean of empty slice")
warnings.filterwarnings("ignore", message="Degrees of freedom <= 0 for slice")
warnings.filterwarnings("ignore", message="Covariance of the parameters could not be estimated")

current = os.path.dirname(os.path.realpath(__file__))
sys.path.append(os.path.dirname(current))
from tools.read_runlist import read_runlist as ext_read_runlist

# Planck LFI 30 GHz map in uK, for the galactic signal seen by the far sidelobes.
m_planck30ghz = 1e6 * hp.read_map("/mn/stornext/d16/cmbco/comap/data/aux_data/planck_maps/LFI_SkyMap_030-BPassCorrected-field-IQU_1024_R3.00_full.fits")

# Comoving distance per degree and per GHz at the CO(1-0) redshift z = 2.9 (h = 0.7), used for
# the power spectrum tests, and the size of one 32.2 MHz frequency channel.
DEG2MPC = 76.22 / 0.7
GHZ2MPC = 699.62 / 0.7 * (1 + 2.9) ** 2 / 115
DZ = 32.2e-3 * GHZ2MPC


class spike_data:
    """One spike, jump or anomaly found in a timestream."""


class spike_list:
    """List of spikes, jumps and anomalies of a scan."""

    def __init__(self):
        self.spikes = []

    def add(self, spike):
        self.spikes.append(spike)

    def sorted(self):
        """Return three lists (spikes, jumps, anomalies), each sorted by decreasing amplitude."""
        lists = [[], [], []]
        for spike in self.spikes:
            lists[spike.type].append(spike)
        for typelist in lists:
            typelist.sort(key=lambda x: np.abs(x.amp), reverse=True)
        return lists


def get_spike_list(sb_mean, sd, scan_id, mjd):
    """Collect the spikes, jumps and anomalies stored in the spike data array `sd`."""
    my_spikes = spike_list()
    for spike_type in range(3):
        for spike in range(1000):
            sbs = sd[0, :, :, spike_type, spike]
            if np.all(sbs == 0):
                break
            max_sb = np.unravel_index(np.argmax(np.abs(sbs), axis=None), sbs.shape)
            max_ind = int(sd[1, max_sb[0], max_sb[1], spike_type, spike]) - 1
            s = spike_data()
            s.amp = sd[0, max_sb[0], max_sb[1], spike_type, spike]
            s.sbs = sbs
            s.ind = np.array((max_sb[0], max_sb[1], max_ind))  # feed, sb, ind
            s.mjd = mjd[max_ind]
            s.data = sb_mean[max_sb[0], max_sb[1], max_ind - 200 : max_ind + 200]
            s.type = spike_type
            s.scanid = scan_id
            my_spikes.add(s)
    return my_spikes


def get_sid(mjd):
    """Sidereal time in degrees (up to a constant phase)."""
    return 360 * ((1.002737811 * mjd) % 1)


def make_map(ra, dec, ra_bins, dec_bins, tod, mask):
    """Bin a timestream (n_freq, n_samp) into a map. Frequencies with mask != 1 stay zero.

    Returns the map and the number of hits, both (n_ra, n_dec, n_freq).
    """
    n_freq = tod.shape[0]
    hits = np.histogram2d(ra, dec, bins=[ra_bins, dec_bins])[0]
    seen = hits > 0
    map = np.zeros((*hits.shape, n_freq))
    nhit = np.zeros_like(map)
    for i in range(n_freq):
        if mask[i] == 1.0:
            nhit[:, :, i] = hits
            map[:, :, i][seen] = np.histogram2d(ra, dec, bins=[ra_bins, dec_bins], weights=tod[i])[0][seen] / hits[seen]
    return map, nhit


def compute_power_spec3d(x, k_bin_edges, dx=1, dy=1, dz=1):
    """Spherically averaged 3D power spectrum of the cube x, in bins of k (1/Mpc).

    Returns the power spectrum, the bin centres and the number of modes per bin.
    """
    n_x, n_y, n_z = x.shape
    Pk_3D = np.abs(fft.fftn(x)) ** 2 * dx * dy * dz / (n_x * n_y * n_z)

    kx = np.fft.fftfreq(n_x, dx) * 2 * np.pi
    ky = np.fft.fftfreq(n_y, dy) * 2 * np.pi
    kz = np.fft.fftfreq(n_z, dz) * 2 * np.pi
    kgrid = np.sqrt(sum(ki**2 for ki in np.meshgrid(kx, ky, kz, indexing="ij")))

    # Average the power over all modes in each k bin (the k = 0 mode is left out).
    nonzero = kgrid > 0
    Pk_nmodes = np.histogram(kgrid[nonzero], bins=k_bin_edges, weights=Pk_3D[nonzero])[0]
    nmodes = np.histogram(kgrid[nonzero], bins=k_bin_edges)[0]
    k = (k_bin_edges[1:] + k_bin_edges[:-1]) / 2.0
    Pk = np.zeros_like(k)
    has_modes = nmodes > 0
    Pk[has_modes] = Pk_nmodes[has_modes] / nmodes[has_modes]
    return Pk, k, nmodes


def compute_power_spec1d_2d(x, k_bin_edges, dx=1, dy=1, dz=1):
    """Power spectra of the cube x along the frequency axis (1D) and the angular axes (2D).

    Returns the 1D spectrum (without k = 0, averaged over pixels), the circularly averaged 2D
    spectrum in bins of k (averaged over frequencies), the bin centres and the modes per bin.
    """
    n_x, n_y, n_z = x.shape
    Pk_1D = np.abs(fft.rfft(x, axis=2)) ** 2 * dz / n_z
    Pk_1D = Pk_1D.mean((0, 1))[1:]

    Pk_2D = np.abs(fft.fftn(x, axes=(0, 1))) ** 2 * (dx * dy) / (n_x * n_y)
    Pk_2D = Pk_2D.mean(2)
    kx = np.fft.fftfreq(n_x, dx) * 2 * np.pi
    ky = np.fft.fftfreq(n_y, dy) * 2 * np.pi
    kgrid = np.sqrt(sum(ki**2 for ki in np.meshgrid(kx, ky, indexing="ij")))

    nonzero = kgrid > 0
    Pk_nmodes = np.histogram(kgrid[nonzero], bins=k_bin_edges, weights=Pk_2D[nonzero])[0]
    nmodes = np.histogram(kgrid[nonzero], bins=k_bin_edges)[0]
    k = (k_bin_edges[1:] + k_bin_edges[:-1]) / 2.0
    Pk = np.zeros_like(k)
    has_modes = nmodes > 0
    Pk[has_modes] = Pk_nmodes[has_modes] / nmodes[has_modes]
    return Pk_1D, Pk, k, nmodes


def signed_chi2(Pk, ps_mean, ps_std):
    """Normalized chi2 of a power spectrum against noise simulations, with a sign.

    (chi2 - n) / sqrt(2 n) is close to a standard normal value for pure noise. The sign is the
    sign of sum(((Pk - mean) / std)^3), so it shows if Pk lies mostly above or below the noise.
    """
    n = len(Pk)
    deviation = (Pk - ps_mean) / ps_std
    return np.sign(np.sum(deviation**3)) * np.abs((np.sum(deviation**2) - n) / np.sqrt(2 * n))


def get_sb_ps(ra, dec, ra_bins, dec_bins, tod, mask, sigma, d_dec, n_k=10):
    """Power spectrum chi2 of one sideband of one scan, compared with white-noise simulations."""
    map, nhit = make_map(ra, dec, ra_bins, dec_bins, tod, mask)
    d_th = d_dec * DEG2MPC
    k_bin_edges = np.logspace(-1.8, np.log10(0.5), n_k)
    seen = nhit > 0
    rms = np.zeros_like(nhit)
    rms[seen] = (sigma[None, None, :] / np.sqrt(nhit))[seen]
    w = np.zeros_like(nhit)
    w[seen] = 1 / rms[seen] ** 2

    Pk = compute_power_spec3d(w * map, k_bin_edges, d_th, d_th, DZ)[0]
    # Power spectra of 100 white-noise maps with the same rms.
    ps_arr = np.zeros((100, n_k - 1))
    for l in range(100):
        map_n = np.random.randn(*rms.shape) * rms
        ps_arr[l] = compute_power_spec3d(w * map_n, k_bin_edges, d_th, d_th, DZ)[0]
    return signed_chi2(Pk, np.mean(ps_arr, axis=0), np.std(ps_arr, axis=0))


def read_runlist(params):
    """Read the runlist on rank 0 and share it with all ranks.

    Returns:
        dict: for each field name, [list of obsids, dict of obsid -> list of scanids, number of
            scans]. Obsids are strings, scanids 8-digit strings.
    """
    fields = {}
    if rank == 0:
        scans = {}
        for scan in ext_read_runlist(params, ignore_existing=False):
            field = scan[4]
            obsid = str(scan[0] // 100)
            if field not in fields:
                fields[field] = [[], scans, 0]
            if obsid not in scans:
                fields[field][0].append(obsid)
                scans[obsid] = []
            scans[obsid].append(f"{scan[0]:08d}")
            fields[field][2] += 1
    return comm.bcast(fields, root=0)


def insert_data_in_array(data, values, name: str):
    """Store a statistic in its column (last axis) of data, if the statistic is in stats_list.

    Works for the data of one scan (n_feeds, n_sidebands, n_stats) and of an obsid
    (n_scans, n_feeds, n_sidebands, n_stats). Statistics not in stats_list are skipped.
    """
    if name in stats_list:
        data[..., stats_list.index(name)] = values


def get_farsidelobe_altaz(ra, dec, altaz, sidelobe_angle=65):
    """Return the horizontal (AltAz) coordinates of the four far sidelobes of the COMAP telescope.

    The far sidelobes lie `sidelobe_angle` degrees from the main beam, at the azimuths
    0, 180, 90 and 270 degrees around it.

    Args:
        ra, dec: mean pointing of each feed (deg).
        altaz (AltAz): horizontal frame of the scan (location and time).
        sidelobe_angle: angle between the main beam and the far sidelobes (deg).

    Returns:
        list: four SkyCoord in the AltAz frame, one per sidelobe, each with one entry per feed.
    """
    pointing = SkyCoord(ra=ra, dec=dec, frame="icrs", unit=(u.deg, u.deg)).transform_to(altaz)
    # Rotation that turns the zenith into the pointing direction of each feed.
    rotation = utils.rotmatrix(pointing.az.radian, raxis="z") @ utils.rotmatrix(np.pi / 2 - pointing.alt.radian, raxis="y")
    sidelobes = []
    for azimuth in [0, 180, 90, 270]:
        # Sidelobe direction for a beam pointing at the zenith, as a unit vector.
        vector = utils.ang2rect((np.array([azimuth, 90 - sidelobe_angle]) * u.deg).to(u.rad).value)
        az, alt = np.rad2deg(utils.rect2ang(np.einsum("kij,j->ki", rotation, vector).T))
        sidelobes.append(SkyCoord(az=az * u.deg, alt=alt * u.deg, frame=pointing.frame))
    return sidelobes


def read_off_galactic_emission(gal_coords):
    """Planck 30 GHz signal (uK) seen by a far sidelobe at the given galactic coordinates.

    The map value is scaled by the far-sidelobe efficiency of 0.4 %.
    """
    return 0.004 * hp.get_interp_val(m_planck30ghz, gal_coords.l.degree, gal_coords.b.degree, lonlat=True)


def get_scan_stats(filepath: str, fieldname: str, map_grid: np.ndarray):
    """Compute all statistics of one scan from its level2 file.

    Returns:
        data: (20 feeds, 4 sidebands, n_stats), the statistics in the order of stats_list.
        [map_list, indices]: per feed and sideband the binned [map, rms] (None if not accepted),
            and the map-grid indices covered by each feed. Used for the power spectrum tests.
    """
    # Read the level2 file. Arrays ending in "_ind" only contain the feeds in the file.
    with h5py.File(filepath, mode="r") as my_file:
        tod_ind = np.array(my_file["tod"][:])
        tod_ind[~np.isfinite(tod_ind)] = 0
        n_det_ind, n_sb, n_freq, n_samp = tod_ind.shape
        if "freq_bin_centers_lowres" in my_file:
            freq_bin_sizes_lowres_MHz = (my_file["freq_bin_centers_lowres"][0, 1] - my_file["freq_bin_centers_lowres"][0, 0]) * 1000
        else:
            freq_bin_sizes_lowres_MHz = 31.25
        sb_mean_ind = np.array(my_file["sb_mean"][:])
        point_tel_ind = np.array(my_file["point_tel"][:])
        point_radec_ind = np.array(my_file["point_cel"][:])
        if "mask_temporal" in my_file:
            temporal_mask_ind = my_file["mask_temporal"][()]
        else:
            temporal_mask_ind = np.ones((n_det_ind, n_samp), dtype=bool)
        mask_ind = my_file["freqmask"][:]
        mask_full_ind = my_file["freqmask_full"][:]
        reason_ind = my_file["freqmask_reason"][:]
        sigma0_ind = my_file["sigma0"][()]
        pixels = np.array(my_file["feeds"][:]) - 1  # feed number -> feed index
        scanid = my_file["scanid"][()]
        feat = my_file["feature"][()]

        airtemp = np.mean(my_file["hk_airtemp"][()])
        dewtemp = np.mean(my_file["hk_dewtemp"][()])
        humidity = np.mean(my_file["hk_humidity"][()])
        pressure = np.mean(my_file["hk_pressure"][()])
        rain = np.mean(my_file["hk_rain"][()])
        winddir = np.mean(my_file["hk_winddir"][()])
        windspeed = np.mean(my_file["hk_windspeed"][()])

        if "el_az_amp" in my_file:
            point_amp_ind = my_file["el_az_amp"][:, :, :, :2]
        else:
            point_amp_ind = np.zeros((n_det_ind, n_sb, 1024, 2))
        # Spike data are not stored in the level2 files, so no spikes, jumps or anomalies are found.
        sd_ind = np.zeros((3, n_det_ind, n_sb, 4, 1000))
        if "poly_coeff" in my_file:
            tod_poly_ind = np.transpose(my_file["poly_coeff"][()], (1, 2, 0, 3))
        else:
            tod_poly_ind = np.zeros((n_det_ind, n_sb, 2, n_samp))
        chi2_ind = np.array(my_file["chi2"])
        if "acceptrate" in my_file:
            acc_ind = np.array(my_file["acceptrate"])
        else:
            acc_ind = np.zeros_like(tod_ind[:, :, 0, 0])
            print("Found no acceptrate")

        # Acceptance rate that only counts the frequency masks from the data-quality tests,
        # not the fixed masks listed here.
        freqmask_reason_string = my_file["freqmask_reason_string"][()]
        specific_freqmask = np.ones_like(mask_full_ind)
        for k in range(len(freqmask_reason_string)):
            if freqmask_reason_string[k] not in [
                "Aliasing suppression (AB_mask)",
                "Aliasing suppression (leak_mask)",
                "Tsys NaN or inf",
                "Tsys < min_tsys",
                "Tsys > running median max",
                "Feed 20",
                "NaN or inf in TOD",
                "Marked channels",
            ]:
                specific_freqmask *= (reason_ind == 2**k) == 0
        acc_ind_specific = np.mean(specific_freqmask, axis=-1)

        mjd = np.array(my_file["tod_time"] if "tod_time" in my_file else my_file["time"])

        # The first 4 PCA components and their amplitudes (zero if fewer components were removed).
        ampl_ind = np.zeros((4, *mask_full_ind.shape))
        pca = np.zeros((4, len(mjd)))
        if "pca_comp" in my_file:
            n_comp = min(4, my_file["pca_comp"].shape[0])
            ampl_ind[:n_comp] = my_file["pca_ampl"][:n_comp]
            pca[:n_comp] = my_file["pca_comp"][:n_comp]
        if "pca_feed_ampl" in my_file:
            pcaf_ampl_ind = my_file["pca_feed_ampl"][:4]
        else:
            pcaf_ampl_ind = np.zeros((4, *mask_full_ind.shape))

        npca_ind = np.zeros((n_det_ind, n_sb))
        npcaf_ind = np.zeros((n_det_ind, n_sb))
        if "n_pca_comp" in my_file:
            npca_ind[:] = my_file["n_pca_comp"][()]
            if "n_pca_feed_comp" in my_file:
                for feed in range(n_det_ind):
                    npcaf_ind[feed, :] = my_file["n_pca_feed_comp"][feed]

        if "Tsys_lowres" in my_file:
            tsys_ind = np.array(my_file["Tsys_lowres"])
        else:
            tsys_ind = np.zeros_like(tod_ind[:, :, :, 0]) + 40

    obsid = int(str(scanid)[:-2])
    n_freq_hr = len(mask_full_ind[0, 0])
    n_det = 20
    data = np.zeros((n_det, n_sb, len(stats_list)), dtype=np.float32)

    # Arrays for all 20 feeds; feeds missing in the file stay zero.
    tod = np.zeros((n_det, n_sb, n_freq, n_samp))
    temporal_mask = np.zeros((n_det, n_samp), dtype=bool)
    mask = np.zeros((n_det, n_sb, n_freq))
    mask_full = np.zeros((n_det, n_sb, n_freq_hr))
    acc = np.zeros((n_det, n_sb))
    acc_specific = np.zeros((n_det, n_sb))
    npca = np.zeros((n_det, n_sb))
    npcaf = np.zeros((n_det, n_sb))
    ampl = np.zeros((4, n_det, n_sb, n_freq_hr))
    pcaf_ampl = np.zeros((4, n_det, n_sb, n_freq_hr))
    tsys = np.zeros((n_det, n_sb, n_freq))
    chi2 = np.zeros((n_det, n_sb, n_freq))
    sd = np.zeros((3, n_det, n_sb, 4, 1000))
    sb_mean = np.zeros((n_det, n_sb, n_samp))
    sigma0 = np.zeros((n_det, n_sb, n_freq))
    point_amp = np.zeros((n_det, n_sb, n_freq_hr, 2))
    tod_poly = np.zeros((n_det, n_sb, 2, n_samp))
    point_tel = np.zeros((n_det, n_samp, 3))
    point_radec = np.zeros((n_det, n_samp, 3))

    tod[pixels] = tod_ind
    temporal_mask[pixels] = temporal_mask_ind
    mask[pixels] = mask_ind
    mask_full[pixels] = mask_full_ind
    acc[pixels] = acc_ind
    acc_specific[pixels] = acc_ind_specific
    ampl[:, pixels, :, :] = ampl_ind
    pcaf_ampl[:, pixels, :, :] = pcaf_ampl_ind
    npca[pixels, :] = npca_ind
    npcaf[pixels, :] = npcaf_ind
    tsys[pixels] = tsys_ind
    chi2[pixels] = chi2_ind
    sd[:, pixels, :, :, :] = sd_ind
    sb_mean[pixels] = sb_mean_ind
    sigma0[pixels] = sigma0_ind
    point_amp[pixels] = point_amp_ind
    tod_poly[pixels] = tod_poly_ind
    point_tel[pixels, :, :2] = point_tel_ind
    point_radec[pixels, :, :2] = point_radec_ind

    # Pointing-template amplitudes (el, az), averaged over the unmasked frequencies.
    az_amp = point_amp[:, :, :, 1] * mask_full
    el_amp = point_amp[:, :, :, 0] * mask_full
    mask_sb_sum = np.nansum(mask_full, axis=2)
    unmasked = mask_sb_sum > 0
    az_amp_sb = np.zeros_like(mask_sb_sum)
    el_amp_sb = np.zeros_like(mask_sb_sum)
    az_amp_sb[unmasked] = np.nansum(az_amp, axis=2)[unmasked] / mask_sb_sum[unmasked]
    el_amp_sb[unmasked] = np.nansum(el_amp, axis=2)[unmasked] / mask_sb_sum[unmasked]

    # Number of spikes, jumps and anomalies per feed and sideband above 5 sigma (sigma = 0.0015).
    spikes, jumps, anomalies = get_spike_list(sb_mean, sd, str(scanid), mjd).sorted()
    n_spikes_sb = (np.array([s.sbs for s in spikes]) > 0.0015 * 5).sum(0)
    n_jumps_sb = (np.array([s.sbs for s in jumps]) > 0.0015 * 5).sum(0)
    n_anom_sb = (np.array([s.sbs for s in anomalies]) > 0.0015 * 5).sum(0)

    tsys_sb = np.nansum((tsys * mask), axis=2) / np.nansum(mask, axis=2)

    # PCA amplitudes relative to the white noise level (radiometer equation), in percent.
    dt = (mjd[1] - mjd[0]) * (24 * 60) * 60  # sample time in seconds
    radiometer = 1 / np.sqrt(freq_bin_sizes_lowres_MHz * 10**6 * dt)
    ampl = np.nanmean(np.abs(ampl), axis=3)
    ampl = 100 * np.sqrt(ampl**2 * pca.std(1)[:, None, None] ** 2 / radiometer**2)
    pcaf_ampl = np.nanmean(np.abs(pcaf_ampl), axis=3)
    pcaf_ampl = 100 * np.sqrt(pcaf_ampl**2 * pca.std(1)[:, None, None] ** 2 / radiometer**2)

    # Store the statistics.
    insert_data_in_array(data, obsid, "obsid")
    insert_data_in_array(data, scanid, "scanid")
    scan_mjd = 0.5 * (mjd[0] + mjd[-1])
    insert_data_in_array(data, scan_mjd, "mjd")
    # Hours from 2 AM local time (UTC - 7).
    hours = (scan_mjd * 24 - 7) % 24
    insert_data_in_array(data, np.minimum(np.abs(2.0 - hours), np.abs(26.0 - hours)), "night")
    insert_data_in_array(data, get_sid(scan_mjd), "sidereal")
    insert_data_in_array(data, 0, "acceptmod_error")

    # Mean azimuth (as a mean direction, so 359 and 1 deg average to 0) and elevation per feed.
    az_rad = np.radians(point_tel[:, :, 0])
    mean_az = np.degrees(np.arctan2(np.mean(np.sin(az_rad), axis=1), np.mean(np.cos(az_rad), axis=1)))
    mean_az = (mean_az + 360) % 360
    mean_el = np.mean(point_tel[:, :, 1], axis=1)
    insert_data_in_array(data, mean_az[:, None], "az")
    insert_data_in_array(data, mean_el[:, None], "el")

    # Sum of the l2gen chi2 over the unmasked frequencies, divided by sqrt(number of frequencies).
    n_freq_sb = np.nansum(mask, axis=2)
    chi2_sb = np.nansum(np.where(mask != 0, chi2, 0), axis=2) / np.sqrt(n_freq_sb)
    chi2_sb[n_freq_sb == 0] = np.nan
    insert_data_in_array(data, chi2_sb, "chi2")

    insert_data_in_array(data, acc, "acceptrate")
    insert_data_in_array(data, acc_specific, "acceptrate_specific")

    # Azimuth chi2: per frequency, bin the normalized TOD in 15 azimuth bins and compare the bin
    # means with pure noise, as (chi2 - n) / sqrt(2 n). Then combine the frequencies.
    nbins = 15
    full_az_chi2 = np.full((n_det, n_sb), np.nan)
    max_az_chi2 = np.full((n_det, n_sb), np.nan)
    med_az_chi2 = np.full((n_det, n_sb), np.nan)
    az = point_tel[:, :, 0]
    for i in range(n_det):
        for j in range(n_sb):
            if acc[i, j]:
                freq_chi2 = np.zeros(n_freq)
                for k in range(n_freq):
                    if mask[i, j, k]:
                        _az = az[i, temporal_mask[i]]
                        _tod = tod[i, j, k, temporal_mask[i]]
                        histsum = np.histogram(_az, bins=nbins, weights=(_tod / sigma0[i, j, k]))[0]
                        nhit = np.histogram(_az, bins=nbins)[0]
                        normhist = histsum / nhit * np.sqrt(nhit)
                        freq_chi2[k] = (np.sum(normhist**2) - nbins) / np.sqrt(2 * nbins)
                full_az_chi2[i, j] = np.sum(freq_chi2) / np.sqrt(np.sum(mask[i, j]))
                max_az_chi2[i, j] = np.max(freq_chi2)
                med_az_chi2[i, j] = np.median(freq_chi2)
    insert_data_in_array(data, full_az_chi2, "az_chi2")
    insert_data_in_array(data, max_az_chi2, "max_az_chi2")
    insert_data_in_array(data, med_az_chi2, "med_az_chi2")

    insert_data_in_array(data, feat, "fbit")
    insert_data_in_array(data, az_amp_sb, "az_amp")
    insert_data_in_array(data, el_amp_sb, "el_amp")
    insert_data_in_array(data, n_spikes_sb, "n_spikes")
    insert_data_in_array(data, n_jumps_sb, "n_jumps")
    insert_data_in_array(data, n_anom_sb, "n_anomalies")
    insert_data_in_array(data, tsys_sb, "tsys")
    insert_data_in_array(data, npca, "npca")
    insert_data_in_array(data, npcaf, "npcaf")
    insert_data_in_array(data, ampl[0], "pca1")
    insert_data_in_array(data, ampl[1], "pca2")
    insert_data_in_array(data, ampl[2], "pca3")
    insert_data_in_array(data, ampl[3], "pca4")
    insert_data_in_array(data, pcaf_ampl[0], "pcf1")
    insert_data_in_array(data, pcaf_ampl[1], "pcf2")
    insert_data_in_array(data, np.sum(ampl + pcaf_ampl, axis=0), "pcsm")
    insert_data_in_array(data, obslog_blacklist[obsid], "blacklisted")

    # Weather forecast value: the worse of the 10-minute chunks at the start and end of the scan.
    try:
        weather = weather_list[np.where(np.isclose(obsid, weather_list))[0]]
        ten_min_in_mjd = 1 / 24.0 / 6.0
        n_chunks = len(weather)
        i_start = min(int((mjd[0] - weather[0, 3]) // ten_min_in_mjd), n_chunks - 1)
        i_end = min(int((mjd[-1] - weather[0, 3]) // ten_min_in_mjd), n_chunks - 1)
        forecast = max(weather[i_start, 2], weather[i_end, 2])
    except IndexError:  # no weather data for this obsid
        forecast = np.nan
    insert_data_in_array(data, forecast, "weather")

    # Kurtosis and skewness of the normalized TOD values.
    kurtosis = np.zeros((n_det, n_sb))
    skewness = np.zeros((n_det, n_sb))
    for i in range(n_det):
        for j in range(n_sb):
            if acc[i, j]:
                normtod = (tod[i, j] / sigma0[i, j, :, None])[mask[i, j] > 0.0].flatten()
                normtod = normtod[normtod != 0]
                kurtosis[i, j] = stats.kurtosis(normtod)
                skewness[i, j] = stats.skew(normtod)
    insert_data_in_array(data, kurtosis, "kurtosis")
    insert_data_in_array(data, skewness, "skewness")

    # Power spectrum chi2 per feed and sideband (ps_chi2), on a 16 x 16 pixel grid of 8 arcmin
    # pixels around the pointing of feed 1. Also bin each feed and sideband on its part of the
    # field map grid, for the power spectrum tests per obsid in get_power_spectra.
    ra = point_radec[:, :, 0]
    dec = point_radec[:, :, 1]
    centre = [(np.max(ra[0]) + np.min(ra[0])) / 2, (np.max(dec[0]) + np.min(dec[0])) / 2]
    d_dec = 8.0 / 60
    d_ra = d_dec / np.cos(centre[1] / 180 * np.pi)
    n_pix = 16
    ra_bins2 = np.linspace(centre[0] - d_ra * n_pix / 2, centre[0] + d_ra * n_pix / 2, n_pix + 1)
    dec_bins2 = np.linspace(centre[1] - d_dec * n_pix / 2, centre[1] + d_dec * n_pix / 2, n_pix + 1)

    if feat == 128:  # the field map grid is relative to the scan centre for this scan type
        field_centre = [np.mean(ra[0]), np.mean(dec[0])]
        ra_grid = map_grid[0] / np.cos(field_centre[1] * np.pi / 180) + field_centre[0]
        dec_grid = map_grid[1] + field_centre[1]
    else:
        ra_grid = map_grid[0]
        dec_grid = map_grid[1]

    # indices[feed] = [[first, last] ra bin, [first, last] dec bin] of the grid covered by the feed.
    indices = np.zeros((n_det, 2, 2)).astype(int)
    ps_chi2 = np.full((n_det, n_sb), np.nan)
    map_list = [[None for _ in range(n_sb)] for _ in range(n_det)]
    for i in range(n_det):
        indices[i, 0, :] = np.digitize((np.min(ra[i]), np.max(ra[i])), ra_grid)
        indices[i, 1, :] = np.digitize((np.min(dec[i]), np.max(dec[i])), dec_grid)
        # Keep the indices inside the grid.
        indices[i, 0, 0] = max(1, indices[i, 0, 0])
        indices[i, 0, 1] = max(min(len(ra_grid) - 1, indices[i, 0, 1]), indices[i, 0, 0])
        indices[i, 1, 0] = max(1, indices[i, 1, 0])
        indices[i, 1, 1] = max(min(len(dec_grid) - 1, indices[i, 1, 1]), indices[i, 1, 0])
        ra_bins = ra_grid[indices[i, 0, 0] - 1 : indices[i, 0, 1] + 1]
        dec_bins = dec_grid[indices[i, 1, 0] - 1 : indices[i, 1, 1] + 1]
        if (len(ra_bins) <= 1) or (len(dec_bins) <= 1):
            continue

        for j in range(n_sb):
            if acc[i, j]:
                map, nhit = make_map(ra[i], dec[i], ra_bins, dec_bins, tod[i, j], mask[i, j])
                seen = nhit > 0
                rms = np.zeros_like(nhit)
                rms[seen] = (sigma0[i, j][None, None, :] / np.sqrt(nhit))[seen]
                map_list[i][j] = [map, rms]
                ps_chi2[i, j] = get_sb_ps(ra[0], dec[0], ra_bins2, dec_bins2, tod[i, j], mask[i, j], sigma0[i, j], d_dec)
    insert_data_in_array(data, ps_chi2, "ps_chi2")

    insert_data_in_array(data, (mjd[-1] - mjd[0]) * 24 * 60, "scan_length")  # minutes

    # Saddlebag (receiver electronics group) of each feed.
    saddlebags = np.zeros((n_det, n_sb))
    saddlebags[(0, 3, 4, 11, 12), :] = 1  # feeds 1, 4, 5, 12, 13
    saddlebags[(5, 13, 14, 15, 16), :] = 2  # feeds 6, 14, 15, 16, 17
    saddlebags[(1, 6, 17, 18, 19), :] = 3  # feeds 2, 7, 18, 19, (20)
    saddlebags[(2, 7, 8, 9, 10), :] = 4  # feeds 3, 8, 9, 10, 11
    insert_data_in_array(data, saddlebags, "saddlebag")

    # 1/f noise of the two polynomial filter components.
    sigma_poly = np.full((n_det, n_sb, 2), np.nan)
    fknee_poly = np.full((n_det, n_sb, 2), np.nan)
    alpha_poly = np.full((n_det, n_sb, 2), np.nan)
    for i in range(n_det):
        for j in range(n_sb):
            if acc[i, j]:
                for l in range(2):
                    sigma_poly[i, j, l], fknee_poly[i, j, l], alpha_poly[i, j, l] = get_noise_params(tod_poly[i, j, l])
                    if np.isnan(sigma_poly[i, j, l]):
                        print("nan in timestream", scanid, i, j, l)
    for l in range(2):
        insert_data_in_array(data, sigma_poly[:, :, l], f"sigma_poly{l}")
        insert_data_in_array(data, fknee_poly[:, :, l], f"fknee_poly{l}")
        insert_data_in_array(data, alpha_poly[:, :, l], f"alpha_poly{l}")

    # Mean and 1/f noise of the sideband-mean timestream.
    power_mean = np.full((n_det, n_sb), np.nan)
    sigma_mean = np.full((n_det, n_sb), np.nan)
    fknee_mean = np.full((n_det, n_sb), np.nan)
    alpha_mean = np.full((n_det, n_sb), np.nan)
    for i in range(n_det):
        for j in range(n_sb):
            if acc[i, j]:
                power_mean[i, j] = np.mean(sb_mean[i, j])
                sigma_mean[i, j], fknee_mean[i, j], alpha_mean[i, j] = get_noise_params(sb_mean[i, j])
                if np.isnan(sigma_mean[i, j]):
                    print("nan in timestream", scanid, i, j)
    insert_data_in_array(data, power_mean, "power_mean")
    insert_data_in_array(data, sigma_mean, "sigma_mean")
    insert_data_in_array(data, fknee_mean, "fknee_mean")
    insert_data_in_array(data, alpha_mean, "alpha_mean")

    # Housekeeping data
    insert_data_in_array(data, airtemp, "airtemp")
    insert_data_in_array(data, dewtemp, "dewtemp")
    insert_data_in_array(data, humidity, "humidity")
    insert_data_in_array(data, pressure, "pressure")
    insert_data_in_array(data, rain, "rain")
    insert_data_in_array(data, winddir, "winddir")
    insert_data_in_array(data, windspeed, "windspeed")

    # Sun and Moon: distance (deg) and direction angle from the pointing of each feed, and flags
    # for being close to the central sidelobe (0-2) or to the outer sidelobes from the feed
    # legs (0-2), which lie at 58-75 deg distance near the angles 0, 90, 180 and 270 deg.
    with solar_system_ephemeris.set("builtin"):
        location = coord.EarthLocation.of_site("OVRO")
        obstime = Time(scan_mjd, format="mjd")
        aa = AltAz(location=location, obstime=obstime)
        bodies = {name: get_body(name, obstime, location).transform_to(aa) for name in ["sun", "moon"]}
    for name, body in bodies.items():
        lat, lon = move_to_frame(np.array([mean_el, mean_az]), [body.alt.deg, body.az.deg])
        dist = (90 - lat)[:, None]
        angle = lon[:, None]
        angle_mod90 = angle % 90
        central_sl = 1.0 * (dist < 40) + 1.0 * (dist < 30)
        outer_sl = (1.0 * (dist > 58.0) * (dist < 75.0) * ((angle_mod90 > 75.0) | (angle_mod90 < 15.0))
                    + 1.0 * (dist > 63.0) * (dist < 70.0) * ((angle_mod90 > 82.0) | (angle_mod90 < 8.0)))
        insert_data_in_array(data, dist, f"{name}_dist")
        insert_data_in_array(data, angle, f"{name}_angle")
        insert_data_in_array(data, central_sl, f"{name}_cent_sl")
        insert_data_in_array(data, outer_sl, f"{name}_outer_sl")
    insert_data_in_array(data, bodies["sun"].alt.deg, "sun_el")

    # Far sidelobes 2-4 (sidelobe 1 always points at the ground): distance to the Sun and Moon,
    # galactic latitude, distance to the galactic centre, and the summed Planck 30 GHz signal.
    sidelobes = get_farsidelobe_altaz(np.mean(ra, axis=1), np.mean(dec, axis=1), aa, sidelobe_angle=65)[1:]
    galactic_sl_signal = 0
    for k, sidelobe in zip([2, 3, 4], sidelobes):
        sl_az = sidelobe.az.radian[:, None]
        sl_alt = sidelobe.alt.radian[:, None]
        for name, body in bodies.items():
            distance = np.rad2deg(coord.angular_separation(sl_az, sl_alt, body.az.radian, body.alt.radian))
            insert_data_in_array(data, distance, f"{name}_dist_sl{k}")
        galactic = sidelobe.transform_to("galactic")
        insert_data_in_array(data, galactic.b.degree[:, None], f"galaxy_sl{k}_lat")
        centre_dist = np.rad2deg(coord.angular_separation(np.deg2rad(galactic.l.degree), np.deg2rad(galactic.b.degree), 0, 0))
        insert_data_in_array(data, centre_dist[:, None], f"galactic_center_dist_sl{k}")
        galactic_sl_signal = galactic_sl_signal + read_off_galactic_emission(galactic)
    insert_data_in_array(data, galactic_sl_signal[:, None], "galactic_sl_signal")

    # Standing-wave statistics sw_01-sw_14 (NaN when the standing-wave file or obsid is missing).
    sw_array = np.full((n_det, 14, n_sb), np.nan)
    i_scan = int(str(scanid)[-2:]) - 2  # scan number within the obsid, from 0
    try:
        with h5py.File(f"/mn/stornext/d22/cmbco/comap/d16/protodir/sw_complete_{fieldname}.h5", mode="r") as my_file:
            sw_array[:] = my_file["%07i/sw_stats" % obsid][()][:, i_scan][:, :, None]
    except (OSError, KeyError, IndexError):
        pass
    for i in range(14):
        insert_data_in_array(data, sw_array[:, i, :], "sw_%02i" % (i + 1))

    return data, [map_list, indices]


def move_to_frame(ang_cent, ang):
    """Express the direction ang = [lat, lon] (deg) in a frame whose pole is ang_cent = [lat, lon].

    Returns [lat, lon] in the new frame (deg): 90 - lat is the distance from the pole, lon the
    direction angle around it.
    """
    lat = ang[0] * np.pi / 180.0
    lon = ang[1] * np.pi / 180.0

    pos = np.zeros((3))

    pos[0] = np.cos(lat) * np.cos(lon)
    pos[1] = np.cos(lat) * np.sin(lon)
    pos[2] = np.sin(lat)

    lat_frame = ang_cent[0] * np.pi / 180.0
    lon_frame = ang_cent[1] * np.pi / 180.0

    pos_rotx = np.zeros((3, len(ang_cent[0])))
    # rotate around z-axis
    pos_rotx[0] = np.cos(lon_frame) * pos[0] + np.sin(lon_frame) * pos[1]
    pos_rotx[1] = -np.sin(lon_frame) * pos[0] + np.cos(lon_frame) * pos[1]
    pos_rotx[2] = pos[2]

    pos_roty = np.zeros_like(pos_rotx)
    # rotate around new y-axis
    pos_roty[0] = (
        np.cos(np.pi / 2 - lat_frame) * pos_rotx[0]
        - np.sin(np.pi / 2 - lat_frame) * pos_rotx[2]
    )
    pos_roty[2] = (
        np.sin(np.pi / 2 - lat_frame) * pos_rotx[0]
        + np.cos(np.pi / 2 - lat_frame) * pos_rotx[2]
    )
    pos_roty[1] = pos_rotx[1]

    out_ang = np.zeros((2, len(ang_cent[0])))
    out_ang[0] = np.arctan2(
        pos_roty[2], np.sqrt(pos_roty[0] ** 2 + pos_roty[1] ** 2)
    )  # np.arccos(pos_roty[2])
    out_ang[1] = np.arctan2(pos_roty[1], pos_roty[0])

    return out_ang * 180 / np.pi


def pad_nans(tod):
    """Replace each NaN by random noise with the mean and std of the 10 samples on each side."""
    n_pad = 10
    nan_indices = np.argwhere(np.isnan(tod))

    for nan_index in nan_indices:
        start_ind = int(max([nan_index - n_pad, 0]))
        end_ind = int(min(([nan_index + n_pad, len(tod) - 1])))
        mean = np.nanmean(tod[start_ind:end_ind])
        std = np.nanstd(tod[start_ind:end_ind])
        tod[nan_index] = mean + np.random.randn() * std
    return tod


def get_noise_params(tod, samprate=50.0):
    """Fit a 1/f noise model to the power spectrum of a timestream.

    Returns (sigma0, fknee, alpha) of P(f) = sigma0^2 (1 + (f / fknee)^alpha), where sigma0 is
    the white noise level from sample-to-sample differences. All three are inf if the fit fails.
    """
    tod = tod[:-20]
    if not np.isfinite(np.mean(tod)):
        tod = pad_nans(tod)
    n = len(tod)
    freq = fft.rfftfreq(n, 1 / samprate)
    p = np.abs(fft.rfft(tod)) ** 2 / n
    # Mean power in 19 logarithmic frequency bins from 0.01 to 10 Hz.
    bins = np.logspace(-2, 1, 20)
    nmodes = np.histogram(freq, bins=bins)[0]
    bin_freqs = np.histogram(freq, bins=bins, weights=freq)[0] / nmodes
    ps = np.histogram(freq, bins=bins, weights=p)[0] / nmodes
    sigma0 = np.std(tod[1:] - tod[:-1]) / np.sqrt(2)

    def one_over_f(freq, alpha, fknee):
        return sigma0**2 * (1.0 + (freq / fknee) ** alpha)

    # Try two starting guesses for (alpha, fknee).
    for p0 in [(-2, 5), (-1, 10)]:
        try:
            alpha, fknee = curve_fit(one_over_f, bin_freqs, ps, p0=p0, sigma=ps / np.sqrt(nmodes))[0]
            return sigma0, fknee, alpha
        except (RuntimeError, ValueError, TypeError, np.linalg.LinAlgError):
            pass
    return np.inf, np.inf, np.inf


def get_scan_data(params, fields: dict, fieldname: str):
    """Compute the statistics of all scans of one field, one obsid per MPI worker at a time.

    Rank 0 hands out the obsids to the other ranks and collects the results.

    Returns:
        On rank 0, scan_list (n_scans) and scan_data (n_scans, 20, 4, n_stats), sorted by scanid.
        On the other ranks, (None, None).
    """
    WORK_TAG = 1
    DIE_TAG = 2
    if rank != 0:
        while True:
            status = MPI.Status()
            obsid_info = comm.recv(source=0, tag=MPI.ANY_TAG, status=status)
            if status.Get_tag() == DIE_TAG:
                return None, None
            comm.send(get_obsid_data(obsid_info), dest=0)

    field = fields[fieldname]
    scan_list = np.zeros(field[2], dtype=np.int32)
    scan_data = np.zeros((field[2], 20, 4, len(stats_list)), dtype=np.float32)
    obsid_infos = [SimpleNamespace(scans=field[1][obsid], n_freqs=params.decimation_freqs, field=fieldname, l2_path=params.level2_dir,
                                   debug_dir=params.accept_mod_debug_maps_dir)
                   for obsid in field[0]]
    n_tasks = len(obsid_infos)
    print(f"Total of {n_tasks} tasks (obsids).")

    # Give each worker (in random order) its first obsid. Workers without an obsid stop.
    workers = np.arange(1, Nproc)
    np.random.shuffle(workers)
    tasks_started = 0
    for worker in workers:
        if tasks_started < n_tasks:
            comm.send(obsid_infos[tasks_started], dest=worker, tag=WORK_TAG)
            tasks_started += 1
            if params.distributed_starting:
                time.sleep(0.5)
            time.sleep(0.01)
        else:
            comm.send(-1, dest=worker, tag=DIE_TAG)

    # Collect the results. A worker that returns a result gets the next obsid, or a stop message.
    i_scan = 0
    progress_bar = tqdm(total=n_tasks, ncols=80)
    for _ in range(n_tasks):
        status = MPI.Status()
        obsid_data = comm.recv(source=MPI.ANY_SOURCE, status=status)
        n_scans = len(obsid_data)
        scan_data[i_scan : i_scan + n_scans] = obsid_data
        scan_list[i_scan : i_scan + n_scans] = obsid_data[:, 0, 0, stats_list.index("scanid")]
        i_scan += n_scans
        progress_bar.update(1)
        if tasks_started < n_tasks:
            comm.send(obsid_infos[tasks_started], dest=status.Get_source(), tag=WORK_TAG)
            tasks_started += 1
        else:
            comm.send(-1, dest=status.Get_source(), tag=DIE_TAG)

    sort_idxs = np.argsort(scan_list)
    return scan_list[sort_idxs], scan_data[sort_idxs]


def get_obsid_data(obsid_info) -> np.ndarray:
    """Compute the statistics of all scans of one obsid, including the power spectrum tests.

    Returns:
        scan_data: (n_scans, 20 feeds, 4 sidebands, n_stats).
    """
    fieldname = obsid_info.field
    # Map grid of the field, from the patch definition file.
    info = patch_info[fieldname]
    field_centre = [0, 0] if fieldname == "NCP" else np.array(info[:2]).astype(float)
    map_radius = int(info[2])  # degrees
    pix_side = int(info[4]) * 4  # arcmin
    dx = np.linspace(-map_radius, map_radius, map_radius * 60 // pix_side + 1)
    map_grid = np.array([dx / np.cos(field_centre[1] * np.pi / 180) + field_centre[0], dx + field_centre[1]])

    scan_data = np.zeros((len(obsid_info.scans), 20, 4, len(stats_list)), dtype=np.float32)
    maps = []
    for i_scan, scanid in enumerate(obsid_info.scans):
        filepath = os.path.join(obsid_info.l2_path, fieldname, f"{fieldname}_0{scanid}.h5")
        scan_data[i_scan], scan_maps = get_scan_stats(filepath, fieldname, map_grid)
        maps.append(scan_maps)
    for name, values in get_power_spectra(maps, map_grid, obsid_info.n_freqs, obsid_info).items():
        insert_data_in_array(scan_data, values, name)
    return scan_data


def weighted_mean_map(weighted_sum: np.ndarray, weight_sum: np.ndarray):
    """Noise-weighted mean map and its rms from the sums of map / rms^2 and of 1 / rms^2.

    Pixels without data are zero in both outputs.
    """
    map = np.zeros_like(weight_sum)
    rms = np.zeros_like(weight_sum)
    seen = weight_sum > 0
    map[seen] = weighted_sum[seen] / weight_sum[seen]
    rms[seen] = np.sqrt(1.0 / weight_sum[seen])
    return map, rms


def save_debug_maps(debug_dir: str, prefix: str, arrays: dict):
    """Save each array as <debug_dir>/<prefix>_<name>.npy, if debug_dir is set."""
    if debug_dir:
        for name, array in arrays.items():
            np.save(f"{debug_dir}/{prefix}_{name}.npy", array)


def get_power_spectra(maps: list, map_grid: np.ndarray, n_freqs: int, obsid_info) -> dict:
    """Power spectrum chi2 tests for all scans of one obsid.

    The binned map of each scan, feed and sideband (from get_scan_stats) is tested alone, and
    noise-weighted sums of them are tested per feed, per scan (s) and per obsid (o), also per
    feed and sideband of the obsid. Each power spectrum is compared with white-noise simulations
    (get_ps_chi2). ps_z and ps_xy test the frequency (1D) and angular (2D) power spectra of
    each scan, feed and sideband.

    Returns:
        dict: statistic name -> array (n_scans, 20 feeds, 4 sidebands). NaN where there is no data.
    """
    # Obsids after 28500 have the slow scanning speed, with their own transfer functions.
    is_slow = int(obsid_info.scans[0][:-2]) > 28500
    n_feeds = 20
    n_sb = 4
    n_k = 10
    n_scans = len(maps)
    ra, dec = map_grid
    d_th = (dec[1] - dec[0]) * DEG2MPC
    misc = np.array([n_k, d_th, DZ])  # saved with the debug maps
    obsid = obsid_info.scans[0][:-2]
    debug_dir = obsid_info.debug_dir

    ps_s_sb_chi2 = np.zeros((n_scans, n_feeds, n_sb))
    ps_s_feed_chi2 = np.zeros((n_scans, n_feeds, n_sb))
    ps_s_chi2 = np.zeros((n_scans, n_feeds, n_sb))
    ps_o_sb_chi2 = np.zeros((n_scans, n_feeds, n_sb))
    ps_o_feed_chi2 = np.zeros((n_scans, n_feeds, n_sb))
    ps_o_chi2 = np.zeros((n_scans, n_feeds, n_sb))
    ps_xy_s_sb_chi2 = np.zeros((n_scans, n_feeds, n_sb))
    ps_z_s_sb_chi2 = np.zeros((n_scans, n_feeds, n_sb))

    # Sums of map / rms^2 and 1 / rms^2 on the field grid, for the whole obsid and per feed.
    sum_obsid = np.zeros((len(ra) - 1, len(dec) - 1, n_sb, n_freqs))
    div_obsid = np.zeros_like(sum_obsid)
    sum_sb_obsid = np.zeros((n_feeds, len(ra) - 1, len(dec) - 1, n_sb, n_freqs))
    div_sb_obsid = np.zeros_like(sum_sb_obsid)
    ind_feed = []
    accepted = np.zeros((n_scans, n_feeds, n_sb))
    for l in range(n_scans):
        map_list, indices = maps[l]
        scan = obsid_info.scans[l]
        sum_scan = np.zeros((len(ra) - 1, len(dec) - 1, n_sb, n_freqs))
        div_scan = np.zeros_like(sum_scan)
        ind_feed.append(indices)
        for i in range(n_feeds):
            ind = indices[i]
            # Grid cells covered by this feed (the indices start at 1).
            cells = (slice(ind[0, 0] - 1, ind[0, 1]), slice(ind[1, 0] - 1, ind[1, 1]))
            map_feed = np.zeros((ind[0, 1] - ind[0, 0] + 1, ind[1, 1] - ind[1, 0] + 1, n_sb, n_freqs))
            rms_feed = np.zeros_like(map_feed)
            for j in range(n_sb):
                if not map_list[i][j]:
                    ps_s_sb_chi2[l, i, j] = np.nan
                    ps_z_s_sb_chi2[l, i, j] = np.nan
                    ps_xy_s_sb_chi2[l, i, j] = np.nan
                    continue
                accepted[l, i, j] = 1.0
                map, rms = map_list[i][j]
                ps_s_sb_chi2[l, i, j] = get_ps_chi2(map, rms, n_k, d_th, DZ, is_slow=is_slow, name="s_sb")
                save_debug_maps(debug_dir, f"{scan}_ps_s_sb", {"chi2": ps_s_sb_chi2, "map": map, "map_rms": rms, "misc": misc})
                ps_z_s_sb_chi2[l, i, j], ps_xy_s_sb_chi2[l, i, j] = get_ps_1d2d_chi2(map, rms, n_k, d_th, DZ)
                save_debug_maps(debug_dir, scan, {"ps_z_s_sb_chi2": ps_z_s_sb_chi2, "ps_xy_s_sb_chi2": ps_xy_s_sb_chi2,
                                                  "ps_z_xy_s_sb_map": map, "ps_z_xy_s_sb_map_rms": rms, "ps_z_xy_s_sb_misc": misc})
                map_feed[:, :, j, :] = map
                rms_feed[:, :, j, :] = rms
                seen = rms > 0
                sum_sb_obsid[i, cells[0], cells[1], j][seen] += map[seen] / rms[seen] ** 2
                div_sb_obsid[i, cells[0], cells[1], j][seen] += 1.0 / rms[seen] ** 2

            if np.sum(accepted[l, i]) == 0:
                ps_s_feed_chi2[l, i, :] = np.nan
                continue
            # All sidebands of the feed together: frequency axis = sideband x frequency.
            nx, ny = map_feed.shape[:2]
            ps_s_feed_chi2[l, i, :] = get_ps_chi2(map_feed.reshape(nx, ny, -1), rms_feed.reshape(nx, ny, -1), n_k, d_th, DZ, is_slow=is_slow, name="s_feed")
            save_debug_maps(debug_dir, f"{scan}_ps_s_feed", {"chi2": ps_s_feed_chi2, "map": map_feed.reshape(nx, ny, -1),
                                                             "map_rms": rms_feed.reshape(nx, ny, -1), "misc": misc})
            seen = rms_feed > 0.0
            sum_scan[cells][seen] += map_feed[seen] / rms_feed[seen] ** 2
            div_scan[cells][seen] += 1.0 / rms_feed[seen] ** 2

        if np.sum(accepted[l]) == 0:
            ps_s_chi2[l] = np.nan
            continue
        # All feeds of the scan together, on the part of the grid covered by the feeds.
        map_scan, rms_scan = weighted_mean_map(sum_scan, div_scan)
        nx, ny = map_scan.shape[:2]
        indices = np.ma.masked_equal(indices, 0, copy=False).astype(int)
        min_ind = np.min(indices[:, :, 0], axis=0)
        max_ind = np.max(indices[:, :, 1], axis=0)
        cover = (slice(min_ind[0] - 1, max_ind[0]), slice(min_ind[1] - 1, max_ind[1]))
        map_scan = map_scan.reshape(nx, ny, -1)[cover]
        rms_scan = rms_scan.reshape(nx, ny, -1)[cover]
        ps_s_chi2[l] = get_ps_chi2(map_scan, rms_scan, n_k, d_th, DZ, is_slow=is_slow, name="s")
        save_debug_maps(debug_dir, f"{scan}_ps_s", {"chi2": ps_s_chi2, "map": map_scan, "map_rms": rms_scan, "misc": misc})
        seen = div_scan > 0.0
        sum_obsid[seen] += sum_scan[seen]
        div_obsid[seen] += div_scan[seen]

    if np.sum(accepted) == 0:
        ps_o_sb_chi2[:] = np.nan
        ps_o_feed_chi2[:] = np.nan
        ps_o_chi2[:] = np.nan
    else:
        # All scans of the obsid together, on the part of the grid covered by any feed.
        map_obsid, rms_obsid = weighted_mean_map(sum_obsid, div_obsid)
        nx, ny = map_obsid.shape[:2]
        ind_feed = np.ma.masked_equal(np.array(ind_feed).astype(int), 0, copy=False).astype(int)
        min_ind = np.min(ind_feed[:, :, :, 0], axis=(0, 1))
        max_ind = np.max(ind_feed[:, :, :, 1], axis=(0, 1))
        cover = (slice(min_ind[0] - 1, max_ind[0]), slice(min_ind[1] - 1, max_ind[1]))
        map_obsid = map_obsid.reshape(nx, ny, -1)[cover]
        rms_obsid = rms_obsid.reshape(nx, ny, -1)[cover]
        ps_o_chi2[:] = get_ps_chi2(map_obsid, rms_obsid, n_k, d_th, DZ, is_slow=is_slow, name="o")
        save_debug_maps(debug_dir, f"{obsid}_ps_o", {"chi2": ps_o_chi2, "map": map_obsid, "map_rms": rms_obsid, "misc": misc})

        # All scans of the obsid together, per feed and sideband, and per feed.
        for i in range(n_feeds):
            min_ind = np.min(ind_feed[:, i, :, 0], axis=0)
            max_ind = np.max(ind_feed[:, i, :, 1], axis=0)
            cover = (slice(min_ind[0] - 1, max_ind[0]), slice(min_ind[1] - 1, max_ind[1]))
            for j in range(n_sb):
                if np.sum(accepted[:, i, j]) == 0:
                    ps_o_sb_chi2[:, i, j] = np.nan
                    continue
                map_sb, rms_sb = weighted_mean_map(sum_sb_obsid[i, :, :, j], div_sb_obsid[i, :, :, j])
                ps_o_sb_chi2[:, i, j] = get_ps_chi2(map_sb[cover], rms_sb[cover], n_k, d_th, DZ, is_slow=is_slow, name="o_sb")
                save_debug_maps(debug_dir, f"{obsid}_f{i}_sb{j}_ps_o_sb", {"chi2": ps_o_sb_chi2, "map": map_sb[cover],
                                                                           "map_rms": rms_sb[cover], "misc": misc})

            if np.sum(accepted[:, i]) == 0:
                ps_o_feed_chi2[:, i] = np.nan
                continue
            map_feed, rms_feed = weighted_mean_map(sum_sb_obsid[i], div_sb_obsid[i])
            nx, ny = map_feed[cover].shape[:2]
            map_feed = map_feed[cover].reshape(nx, ny, -1)
            rms_feed = rms_feed[cover].reshape(nx, ny, -1)
            ps_o_feed_chi2[:, i, :] = get_ps_chi2(map_feed, rms_feed, n_k, d_th, DZ, is_slow=is_slow, name="o_feed")
            save_debug_maps(debug_dir, f"{obsid}_f{i}_ps_o_feed", {"chi2": ps_o_feed_chi2, "map": map_feed, "map_rms": rms_feed, "misc": misc})

    return {
        "ps_s_sb_chi2": ps_s_sb_chi2,
        "ps_s_feed_chi2": ps_s_feed_chi2,
        "ps_s_chi2": ps_s_chi2,
        "ps_o_sb_chi2": ps_o_sb_chi2,
        "ps_o_feed_chi2": ps_o_feed_chi2,
        "ps_o_chi2": ps_o_chi2,
        "ps_z_s_sb_chi2": ps_z_s_sb_chi2,
        "ps_xy_s_sb_chi2": ps_xy_s_sb_chi2,
    }


def get_ps_chi2(map, rms, n_k, d_th, dz, is_slow=False, name=""):
    """Power spectrum chi2 of a map against white-noise simulations with the same rms.

    The power spectrum is divided by the transfer function TFs/<name>_tf_median_<slow|fast>.npy,
    which describes how much power the pipeline filters remove. Returns NaN if fewer than 5
    k bins have power.
    """
    transfer = np.load(f"{current}/TFs/{name}_tf_median_{'slow' if is_slow else 'fast'}.npy")
    seen = rms > 0
    k_bin_edges = np.logspace(-1.8, np.log10(0.5), n_k)
    w = np.zeros_like(rms)
    w[seen] = 1 / rms[seen] ** 2

    Pk = compute_power_spec3d(w * map, k_bin_edges, d_th, d_th, dz)[0]
    use = (Pk > 0) * np.isfinite(transfer)
    ps_arr = np.zeros((100, n_k - 1))
    for l in range(100):
        map_n = np.random.randn(*rms.shape) * rms
        ps_arr[l] = compute_power_spec3d(w * map_n, k_bin_edges, d_th, d_th, dz)[0]
    if np.sum(use) < 5:
        return np.nan
    ps_mean = np.mean(ps_arr, axis=0)
    ps_std = np.std(ps_arr, axis=0) / transfer
    return signed_chi2((Pk / transfer)[use], ps_mean[use], ps_std[use])


def get_ps_1d2d_chi2(map, rms, n_k, d_th, dz):
    """Chi2 of the frequency (1D) and angular (2D) power spectra of a map against white noise.

    Returns (chi2_1D, chi2_2D). chi2_2D is NaN if fewer than 2 k bins have power.
    """
    seen = rms > 0
    k_bin_edges = np.logspace(-1.45, np.log10(0.1), n_k)
    w = np.zeros_like(rms)
    w[seen] = 1 / rms[seen] ** 2

    Pk_1D, Pk = compute_power_spec1d_2d(w * map, k_bin_edges, d_th, d_th, dz)[:2]
    use = Pk > 0
    ps_arr = np.zeros((100, n_k - 1))
    ps_arr_1D = np.zeros((100, len(Pk_1D)))
    for l in range(100):
        map_n = np.random.randn(*rms.shape) * rms
        ps_arr_1D[l], ps_arr[l] = compute_power_spec1d_2d(w * map_n, k_bin_edges, d_th, d_th, dz)[:2]

    chi2_1D = signed_chi2(Pk_1D, np.mean(ps_arr_1D, axis=0), np.std(ps_arr_1D, axis=0))
    if np.sum(use) < 2:
        return chi2_1D, np.nan
    return chi2_1D, signed_chi2(Pk[use], np.mean(ps_arr, axis=0)[use], np.std(ps_arr, axis=0)[use])


def get_patch_info(path: str) -> dict:
    """Read the patch definition file: field name -> [ra, dec, radius, ..., pixel size, ...]."""
    with open(path, "r") as f:
        lines = [line.split() for line in f.read().splitlines()]
    return {line[0]: line[1:7] for line in lines[:-1]}


if __name__ == "__main__":
    comm = MPI.COMM_WORLD
    Nproc = comm.Get_size()
    rank = comm.Get_rank()
    if Nproc < 2:
        raise ValueError("make_scan_data.py needs at least 2 MPI processes (one master and one or more workers).")

    from l2gen_argparser import parser
    params = parser.parse_args()
    if not params.runlist:
        raise ValueError("A runlist must be specified in parameter file or terminal.")

    # The columns of the scan database are the statistics listed in the accept_params file.
    spec = importlib.util.spec_from_file_location(params.accept_mod_params[:-3], os.path.join(current, params.accept_mod_params))
    accept_params = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(accept_params)
    stats_list = list(accept_params.stats_cut.keys())

    fields = read_runlist(params)
    patch_info = get_patch_info(params.patch_definition_file)
    weather_list = np.loadtxt(params.weather_filepath)
    obslog_blacklist = np.load(params.observerlog_blacklist_filepath)
    id_string = params.accept_data_id_string + "_" if params.accept_data_id_string else ""

    for fieldname in fields:
        scan_list, scan_data = get_scan_data(params, fields, fieldname)
        if rank == 0:
            filename = params.accept_data_folder + "scan_data_" + id_string + fieldname + ".h5"
            with h5py.File(filename, "w") as my_file:
                my_file["scan_list"] = scan_list
                my_file["scan_data"] = scan_data
                my_file["stats_list"] = np.array(stats_list, dtype=h5py.special_dtype(vlen=str))
                for key, value in vars(params).items():  # hdf5 cannot store None
                    my_file[f"params/{key}"] = "None" if value is None else value
            print(f"Saved scan data to {filename}")

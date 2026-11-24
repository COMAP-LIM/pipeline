"""Build the scan database (housekeeping and data statistics per scan, feed and sideband).

Reads the filtered level2 files of all scans in the runlist and writes one file
`scan_data_<accept_data_id_string>_<field>.h5` per field to `accept_data_folder`.
The statistics computed are the keys of `stats_cut` in the `--accept_mod_params` file.
The data selection and split flags are made afterwards from this file by accept_mod.py.

Run with MPI, e.g.: mpirun -n 64 python -u -m mpi4py accept_mod/make_scan_data.py -p <param file>
"""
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
from scipy.interpolate import CubicSpline
import healpy as hp
import os
import sys
import importlib
import time
import warnings
from tqdm import tqdm
from mpi4py import MPI

from pixell import utils

# Suppress numpy divide-by-zero / invalid-value RuntimeWarnings globally.
warnings.filterwarnings("ignore", message="invalid value encountered in divide")
np.seterr(invalid="ignore")

current = os.path.dirname(os.path.realpath(__file__))
parent_directory = os.path.dirname(current)
sys.path.append(parent_directory)
from tools.read_runlist import read_runlist as ext_read_runlist

warnings.filterwarnings("ignore", message="invalid value encountered in true_divide")
warnings.filterwarnings("ignore", message="invalid value encountered in power")
warnings.filterwarnings("ignore", message="invalid value encountered in double_scalars")
warnings.filterwarnings("ignore", message="invalid value encountered in multiply")
warnings.filterwarnings("ignore", message="Mean of empty slice.")
warnings.filterwarnings("ignore", message="Mean of empty slice")
warnings.filterwarnings("ignore", message="divide by zero encountered in true_divide")
warnings.filterwarnings("ignore", message="divide by zero encountered in true_divide")
warnings.filterwarnings("ignore", message="divide by zero encountered in divide")
warnings.filterwarnings(
    "ignore", message="Covariance of the parameters could not be estimated"
)
warnings.filterwarnings("ignore", message="Degrees of freedom <= 0 for slice.")
os.environ["OMP_NUM_THREADS"] = "1"

m_planck30ghz = hp.read_map("/mn/stornext/d16/cmbco/comap/data/aux_data/planck_maps/LFI_SkyMap_030-BPassCorrected-field-IQU_1024_R3.00_full.fits")

class spike_data:
    def __init__(self):
        self.spike_types = ["spike", "jump", "anomaly", "edge spike"]
        pass


class spike_list:
    def __init__(self):
        self.spikes = []
        self.spike_types = ["spike", "jump", "anomaly", "edge spike"]

    def add(self, spike):
        self.spikes.append(spike)

    def addlist(self, sp_list):
        for sp in sp_list:
            self.add(sp)

    def sorted(self):
        lists = [[], [], []]
        for spike in self.spikes:
            lists[spike.type].append(spike)
        for typelist in lists:
            typelist.sort(
                key=lambda x: np.abs(x.amp), reverse=True
            )  # hat tip: https://stackoverflow.com/a/403426/5238625
        return lists


def get_spike_list(sb_mean, sd, scan_id, mjd):
    # cutoff = 0.0015 * 8.0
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
    return 360 * ((1.002737811 * mjd) % 1)


def make_map(ra, dec, ra_bins, dec_bins, tod, mask):
    n_freq, n_samp = tod.shape

    # print(ra_bins)
    # print(dec_bins)
    # print(ra.shape)
    # print(dec.shape)
    n_pix_ra = len(ra_bins) - 1
    n_pix_dec = len(dec_bins) - 1
    map = np.zeros((n_pix_ra, n_pix_dec, n_freq))
    nhit = np.zeros_like(map)
    for i in range(n_freq):
        if mask[i] == 1.0:
            nhit[:, :, i] = np.histogram2d(ra, dec, bins=[ra_bins, dec_bins])[0]
            where = np.where(nhit[:, :, i] > 0)
            map[:, :, i][where] = (
                np.histogram2d(ra, dec, bins=[ra_bins, dec_bins], weights=tod[i, :])[0][
                    where
                ]
                / nhit[:, :, i][where]
            )
    return map, nhit


def compute_power_spec3d(x, k_bin_edges, dx=1, dy=1, dz=1):
    n_x, n_y, n_z = x.shape
    Pk_3D = np.abs(fft.fftn(x)) ** 2 * dx * dy * dz / (n_x * n_y * n_z)

    kx = np.fft.fftfreq(n_x, dx) * 2 * np.pi
    ky = np.fft.fftfreq(n_y, dy) * 2 * np.pi
    kz = np.fft.fftfreq(n_z, dz) * 2 * np.pi

    kgrid = np.sqrt(sum(ki**2 for ki in np.meshgrid(kx, ky, kz, indexing="ij")))

    Pk_nmodes = np.histogram(
        kgrid[kgrid > 0], bins=k_bin_edges, weights=Pk_3D[kgrid > 0]
    )[0]
    nmodes = np.histogram(kgrid[kgrid > 0], bins=k_bin_edges)[0]

    k = (k_bin_edges[1:] + k_bin_edges[:-1]) / 2.0
    Pk = np.zeros_like(k)
    Pk[np.where(nmodes > 0)] = (
        Pk_nmodes[np.where(nmodes > 0)] / nmodes[np.where(nmodes > 0)]
    )
    return Pk, k, nmodes


def compute_power_spec1d_2d(x, k_bin_edges, dx=1, dy=1, dz=1):
    n_x, n_y, n_z = x.shape
    Pk_1D = np.abs(fft.rfft(x, axis=2)) ** 2 * dz / n_z
    kz = np.fft.rfftfreq(n_z, dz) * 2 * np.pi

    Pk_1D = Pk_1D.mean((0, 1))
    Pk_1D = Pk_1D[1:]

    Pk_2D = np.abs(fft.fftn(x, axes=(0, 1))) ** 2 * (dx * dy) / (n_x * n_y)
    kx = np.fft.fftfreq(n_x, dx) * 2 * np.pi
    ky = np.fft.fftfreq(n_y, dy) * 2 * np.pi

    kgrid = np.sqrt(sum(ki**2 for ki in np.meshgrid(kx, ky, indexing="ij")))

    Pk_2D = Pk_2D.mean(2)

    Pk_nmodes = np.histogram(
        kgrid[kgrid > 0], bins=k_bin_edges, weights=Pk_2D[kgrid > 0]
    )[0]
    nmodes = np.histogram(kgrid[kgrid > 0], bins=k_bin_edges)[0]

    k = (k_bin_edges[1:] + k_bin_edges[:-1]) / 2.0
    Pk = np.zeros_like(k)
    Pk[np.where(nmodes > 0)] = (
        Pk_nmodes[np.where(nmodes > 0)] / nmodes[np.where(nmodes > 0)]
    )
    return Pk_1D, Pk, k, nmodes


def get_sb_ps(
    ra, dec, ra_bins, dec_bins, tod, mask, sigma, d_dec, n_k=10, is_slow=False
):
    if is_slow:
        with h5py.File(
            "/mn/stornext/d5/data/nilsoles/nils/dummy_pipeline/power_spectrum/transfer_functions/tf_all_ones.h5",
            "r",
        ) as f:
            # with h5py.File("/mn/stornext/d5/data/nilsoles/nils/pipeline/power_spectrum/transfer_functions/tf_slow_scans.h5", "r") as f:
            tf = f["/spherically_averaged/transfer_function"][2:]
            k_tf = f["/spherically_averaged/k_bin_centers"][2:]
    else:
        with h5py.File(
            "/mn/stornext/d5/data/nilsoles/nils/dummy_pipeline/power_spectrum/transfer_functions/tf_all_ones.h5",
            "r",
        ) as f:
            # with h5py.File("/mn/stornext/d5/data/nilsoles/nils/pipeline/power_spectrum/transfer_functions/tf_fast_scans.h5", "r") as f:
            tf = f["/spherically_averaged/transfer_function"][2:]
            k_tf = f["/spherically_averaged/k_bin_centers"][2:]
    tf_interp_log = CubicSpline(np.log10(k_tf), np.log10(tf))

    def tf_interp(k_tf):
        return 10 ** tf_interp_log(np.log10(k_tf))

    map, nhit = make_map(ra, dec, ra_bins, dec_bins, tod, mask)
    h = 0.7
    deg2Mpc = 76.22 / h
    GHz2Mpc = 699.62 / h * (1 + 2.9) ** 2 / 115

    d_th = d_dec * deg2Mpc

    dz = 32.2e-3 * GHz2Mpc

    k_bin_edges = np.logspace(-1.8, np.log10(0.5), n_k)
    where = np.where(nhit > 0)
    rms = np.zeros_like(nhit)
    rms[where] = (sigma[None, None, :] / np.sqrt(nhit))[where]
    w = np.zeros_like(nhit)
    w[where] = 1 / rms[where] ** 2
    # w = w / np.

    Pk, k, nmodes = compute_power_spec3d(w * map, k_bin_edges, d_th, d_th, dz)
    n_sim = 100
    ps_arr = np.zeros((n_sim, n_k - 1))
    for l in range(n_sim):
        map_n = np.random.randn(*rms.shape) * rms
        ps_arr[l] = compute_power_spec3d(w * map_n, k_bin_edges, d_th, d_th, dz)[0]

    # transfer = 1.0 / np.exp((0.055/k) ** 2.5)  # 6.7e5 / np.exp((0.055/k) ** 2.5)#1.0 / np.exp((0.03/k) ** 2)   ######## Needs to be tested!
    transfer = tf_interp(k)

    ps_mean = np.mean(ps_arr, axis=0)
    ps_std = np.std(ps_arr, axis=0) / transfer
    Pk = Pk / transfer

    n_chi2 = len(k)
    chi = np.sum(((Pk - ps_mean) / ps_std) ** 3)
    chi2 = np.sign(chi) * np.abs(
        (np.sum(((Pk - ps_mean) / ps_std) ** 2) - n_chi2) / np.sqrt(2 * n_chi2)
    )
    return chi2, Pk, ps_mean, ps_std, transfer, map, rms


# From Tony Li
def read_runlist(params):
    fields = {}
    if rank == 0:
        scans = {}
        unique_fields = []
        runlist = ext_read_runlist(params, ignore_existing=False)
        for scan in runlist:
            field = scan[4]
            if not field in unique_fields:
                unique_fields.append(field)
        for field in unique_fields:
            fields[field] = []
            obsids_in_this_field = []
            n_scans_in_this_field = 0
            for scan in runlist:
                if scan[4] == field:
                    obsid = str(scan[0] // 100)
                    if not obsid in scans:
                        obsids_in_this_field.append(obsid)
                        scans[obsid] = []
                    scans[obsid].append(f"{scan[0]:08d}")
                    n_scans_in_this_field += 1
            fields[field] = [obsids_in_this_field, scans, n_scans_in_this_field]
    fields = comm.bcast(fields, root=0)
    return fields


def insert_data_in_array(data, indata, stats_string, obsid=False):
    try:
        index = stats_list.index(stats_string)
        if obsid:
            data[:, :, :, index] = indata
        else:
            data[:, :, index] = indata
    except ValueError:
        print('Did not find statistic "' + stats_string + '" in stats list.')


def get_farsidelobe_altaz(ra, dec, altaz, sidelobe_angle=65):
    """Return the AltAz coordinates of the four 65 degree
    far-sidelobes of the COMAP Pathfinder/wide telescopes

    Args:
        time (astropy.Time): Time of a given scan in astropy.Time
        ra (float): Mean scan RA coordinate
        dec (float): Mean scan Dec coordinate
        altaz (AltAz): Astropy AltAz frame for local horizontal telescope coordinate system
        sidelobe_angle(float): Far sidelobe angle of COMAP telescope (default 65 degrees)

    Returns:
        dict: Dictionary of SkyCoords of each of the four far-sidelobes
        of the COMAP Pathfinder/wide telescope
    """

    mean_pointing = SkyCoord(ra=ra, dec=dec, frame="icrs", unit=(u.deg, u.deg))

    comap_fields_altaz = mean_pointing.transform_to(altaz)

    sidelobe1 = np.array([0, 90 - sidelobe_angle]) * u.deg
    sidelobe2 = np.array([180, 90 - sidelobe_angle]) * u.deg
    sidelobe3 = np.array([90, 90 - sidelobe_angle]) * u.deg
    sidelobe4 = np.array([270, 90 - sidelobe_angle]) * u.deg

    vector_sidelobe1 = utils.ang2rect((sidelobe1.to(u.rad)).value)
    vector_sidelobe2 = utils.ang2rect((sidelobe2.to(u.rad)).value)
    vector_sidelobe3 = utils.ang2rect((sidelobe3.to(u.rad)).value)
    vector_sidelobe4 = utils.ang2rect((sidelobe4.to(u.rad)).value)

    sidelobes = [vector_sidelobe1, vector_sidelobe2, vector_sidelobe3, vector_sidelobe4]

    new_sidelobes = []

    rotation_y = utils.rotmatrix(np.pi / 2 - comap_fields_altaz.alt.radian, raxis="y")

    rotation_z = utils.rotmatrix(comap_fields_altaz.az.radian, raxis="z")

    rotation = rotation_z @ rotation_y

    for sidelobe in sidelobes:

        new_sidelobe = np.einsum("kij,j->ki", rotation, sidelobe).T
        new_sidelobe_ang = np.rad2deg(utils.rect2ang(new_sidelobe))
        new_coords = SkyCoord(
            az=new_sidelobe_ang[0, :] * u.deg,
            alt=new_sidelobe_ang[1, :] * u.deg,
            frame=comap_fields_altaz.frame,
        )
        new_sidelobes.append(new_coords)

    return new_sidelobes

def read_off_galactic_emission(gal_coords):
    """
    Read in Planck 30 GHz map and return the emission at the given galactic coordinates

    Args:
        gal_coords (SkyCoord): Galactic coordinates of the telescope pointing

    Returns:
        float: Sidelobe signal at the given galactic coordinates
    """
    
    sidelobe_efficiency = 0.004
    

    sidelobe_signal = hp.get_interp_val(1e6 * m_planck30ghz, gal_coords.l.degree, gal_coords.b.degree, lonlat=True)
    sidelobe_signal *= sidelobe_efficiency
    
    return sidelobe_signal

    


def get_scan_stats(filepath, map_grid=None):
    n_stats = len(stats_list)
    try:
        with h5py.File(filepath, mode="r") as my_file:
            freq_decimation_factor = my_file["decimation_nu"][()]
    except:
        print(f"CANNOT OPEN CORRUPT OR NON-EXISTING FILE: {filepath}")
    with h5py.File(filepath, mode="r") as my_file:
        tod_ind = np.array(my_file["tod"][:])
        tod_ind[~np.isfinite(tod_ind)] = 0
        # print(np.sum(np.isfinite(tod_ind)), np.size(tod_ind), tod_ind.shape)
        n_det_ind, n_sb, n_freq, n_samp = tod_ind.shape
        freq_decimation_factor = my_file["decimation_nu"][()]
        try:
            freq_bin_sizes_lowres_MHz = (
                my_file["freq_bin_centers_lowres"][0, 1]
                - my_file["freq_bin_centers_lowres"][0, 0]
            ) * 1000
        except:
            freq_bin_sizes_lowres_MHz = 31.25
        sb_mean_ind = np.array(my_file["sb_mean"][:])
        point_tel_ind = np.array(my_file["point_tel"][:])
        point_radec_ind = np.array(my_file["point_cel"][:])
        # mask_ind = my_file['freqmask'][:]
        # mask_full_ind = my_file['freqmask_full'][:]
        try:
            temporal_mask_ind = my_file["mask_temporal"][()]
        except:
            temporal_mask_ind = np.ones((n_det_ind, n_samp), dtype=bool)
        mask_ind = my_file["freqmask"][:]
        mask_full_ind = my_file["freqmask_full"][:]
        reason_ind = my_file["freqmask_reason"][:]
        sigma0_ind = my_file["sigma0"][()]
        # n_nan_ind = my_file['n_nan'][()]
        # n_nan_ind = my_file['n_nans'][()]

        # pixels = np.array(my_file['pixels'][:]) - 1
        pixels = np.array(my_file["feeds"][:]) - 1
        # pix2ind = my_file['pix2ind'][:]
        pix2ind = my_file["pix2ind_fortran"][:]
        scanid = my_file["scanid"][()]
        feat = my_file["feature"][()]

        airtemp = np.mean(my_file["hk_airtemp"][()])
        dewtemp = np.mean(my_file["hk_dewtemp"][()])
        humidity = np.mean(my_file["hk_humidity"][()])
        pressure = np.mean(my_file["hk_pressure"][()])
        rain = np.mean(my_file["hk_rain"][()])
        winddir = np.mean(my_file["hk_winddir"][()])
        windspeed = np.mean(my_file["hk_windspeed"][()])

        try:
            point_amp_ind = my_file["el_az_amp"][:, :, :, :2]
            # point_amp_ind = np.nanmean(my_file['el_az_stats'][()], axis=3) #### mean over chunk axis
            # 3, 19, 4, 1024 => 19, 4, 1024, 2
        except:
            point_amp_ind = np.zeros((n_det_ind, n_sb, 1024, 2))
        # try:
        #     sd_ind = np.array(my_file['spike_data'])
        #     if (sd_ind.shape[0] == 0):
        #         sd_ind = np.zeros((3, n_det_ind, n_sb, 4, 1000))
        # except:
        sd_ind = np.zeros((3, n_det_ind, n_sb, 4, 1000))
        # use_freq_filter = my_file['use_freq_filter'][()]
        # if not use_freq_filter:
        # tod_poly_ind = my_file['tod_poly'][()]
        # try:
        if "poly_coeff" in my_file:
            tod_poly_ind = np.transpose(my_file["poly_coeff"][()], (1, 2, 0, 3))
        else:
            tod_poly_ind = np.zeros((n_det_ind, n_sb, 2, n_samp))
        # except KeyError:
        #     tod_poly_ind = np.zeros((n_det_ind, n_sb, 2, n_samp))
        # try:
        chi2_ind = np.array(my_file["chi2"])
        # except KeyError:
        #     chi2_ind = np.zeros_like(tod_ind[:,:,:,0])
        try:
            acc_ind = np.array(my_file["acceptrate"])
        except KeyError:
            acc_ind = np.zeros_like(tod_ind[:, :, 0, 0])
            print("Found no acceptrate")

        freqmask_reason = my_file["freqmask_reason"][()]
        freqmask_reason_string = my_file["freqmask_reason_string"][()]
        specific_freqmask = np.ones_like(mask_full_ind)
        for k in range(len(freqmask_reason_string)):
            _freqmask = (freqmask_reason == 2**k) == 0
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
                specific_freqmask *= _freqmask
        acc_ind_specific = np.mean(specific_freqmask, axis=-1)

        try:
            time = np.array(my_file["tod_time"])
        except:
            time = np.array(my_file["time"])
        mjd = time

        ampl_ind = np.zeros((4, *mask_full_ind.shape))
        pca = np.zeros((4, time.shape[-1]))
        # try:
        if "pca_comp" in my_file:
            # eigv = np.array(my_file['pca_eigv'])
            if np.array(my_file["pca_comp"]).shape[0] >= 4:
                ampl_ind[:] = np.array(my_file["pca_ampl"])[:4]
                pca[:] = np.array(my_file["pca_comp"])[:4]
            else:
                ampl_ind[: np.array(my_file["pca_comp"]).shape[0]] = np.array(
                    my_file["pca_ampl"]
                )[: np.array(my_file["pca_comp"]).shape[0]]
                pca[: np.array(my_file["pca_comp"]).shape[0]] = np.array(
                    my_file["pca_comp"]
                )[:]
        # except KeyError:
        else:
            pca = np.zeros((4, 10000))
            # eigv = np.zeros(0)
            # print('Found no pca comps', scanid)

        if "pca_feed_ampl" in my_file:
            pcaf_ampl_ind = my_file["pca_feed_ampl"][:4]
        else:
            pcaf_ampl_ind = np.zeros((4, *mask_full_ind.shape))

        npca_ind = np.zeros((n_det_ind, n_sb))
        npcaf_ind = np.zeros((n_det_ind, n_sb))
        for feed in range(n_det_ind):
            try:
                npca_ind[feed, :] = my_file["n_pca_comp"][()]
                npcaf_ind[feed, :] = my_file["n_pca_feed_comp"][feed]
            except:
                pass

        try:
            tsys_ind = np.array(my_file["Tsys_lowres"])
        except KeyError:
            tsys_ind = np.zeros_like(tod_ind[:, :, :, 0]) + 40
            # print("Found no tsys")
    # except KeyboardInterrupt:
    #     sys.exit()
    # except:
    #     print('Could not load file', filepath, 'returning nans')
    #     data = np.zeros((20, 4, n_stats), dtype=np.float32)
    #     data[:] = np.nan
    #     indices = np.zeros((20, 2, 2)).astype(int)
    #     map_list = [[None for _ in range(4)] for _ in range(20)]

    #     return data, [map_list, indices]

    t0 = time[0]
    time = (time - time[0]) * (24 * 60)  # minutes

    obsid = int(str(scanid)[:-2])

    n_freq_hr = len(mask_full_ind[0, 0])
    n_det = 20

    data = np.zeros((n_det, n_sb, n_stats), dtype=np.float32)

    ## transform to full arrays with all pixels
    tod = np.zeros((n_det, n_sb, n_freq, n_samp))
    temporal_mask = np.zeros((n_det, n_samp), dtype=bool)
    mask = np.zeros((n_det, n_sb, n_freq))
    mask_full = np.zeros((n_det, n_sb, n_freq_hr))
    # n_nan = np.zeros((n_det, n_sb, n_freq_hr))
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
    reason = np.zeros((n_det, n_sb, n_freq_hr))
    sigma0 = np.zeros((n_det, n_sb, n_freq))
    point_amp = np.zeros((n_det, n_sb, n_freq_hr, 2))
    tod_poly = np.zeros((n_det, n_sb, 2, n_samp))
    point_tel = np.zeros((n_det, n_samp, 3))
    point_radec = np.zeros((n_det, n_samp, 3))

    tod[pixels] = tod_ind
    temporal_mask[pixels] = temporal_mask_ind
    mask[pixels] = mask_ind
    mask_full[pixels] = mask_full_ind
    # n_nan[pixels] = n_nan_ind
    reason[pixels] = reason_ind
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

    az_amp = point_amp[:, :, :, 1]
    el_amp = point_amp[:, :, :, 0]

    mask_sum = np.nansum(
        mask_full.reshape((n_det, n_sb, n_freq, freq_decimation_factor)), axis=3
    )
    az_amp = az_amp * mask_full
    el_amp = el_amp * mask_full

    az_amp_lowres = (
        np.nansum(az_amp.reshape((n_det, n_sb, n_freq, freq_decimation_factor)), axis=3)
        / mask_sum
    )

    el_amp_lowres = (
        np.nansum(el_amp.reshape((n_det, n_sb, n_freq, freq_decimation_factor)), axis=3)
        / mask_sum
    )

    mask_sb_sum = np.nansum(mask_full, axis=2)
    where = mask_sb_sum > 0
    az_amp_sb = np.zeros_like(mask_sb_sum)
    el_amp_sb = np.zeros_like(mask_sb_sum)
    az_amp_sb[where] = np.nansum(az_amp, axis=2)[where] / mask_sb_sum[where]
    el_amp_sb[where] = np.nansum(el_amp, axis=2)[where] / mask_sb_sum[where]

    my_spikes = get_spike_list(sb_mean, sd, str(scanid), mjd)
    sortedlists = my_spikes.sorted()
    n_spikes = len(sortedlists[0])
    n_jumps = len(sortedlists[1])
    n_anom = len(sortedlists[2])

    # cutoff = 0.0015 * 8.0
    n_sigma_spikes = 5  # Get from param file   ########################
    n_spikes_sb = (
        np.array([s.sbs for s in sortedlists[0]]) > 0.0015 * n_sigma_spikes
    ).sum(0)
    n_jumps_sb = (
        np.array([s.sbs for s in sortedlists[1]]) > 0.0015 * n_sigma_spikes
    ).sum(0)
    n_anom_sb = (
        np.array([s.sbs for s in sortedlists[2]]) > 0.0015 * n_sigma_spikes
    ).sum(0)

    mask_sb_sum_lowres = np.nansum(mask, axis=2)
    tsys_sb = np.nansum((tsys * mask), axis=2) / mask_sb_sum_lowres

    dt = (time[1] - time[0]) * 60  # seconds
    radiometer = 1 / np.sqrt(freq_bin_sizes_lowres_MHz * 10**6 * dt)
    ampl = np.nanmean(np.abs(ampl), axis=3)
    ampl = 100 * np.sqrt(ampl**2 * pca.std(1)[:, None, None] ** 2 / radiometer**2)
    # ampl[np.where(ampl == 0)] = np.nan
    pcaf_ampl = np.nanmean(np.abs(pcaf_ampl), axis=3)
    pcaf_ampl = 100 * np.sqrt(
        pcaf_ampl**2 * pca.std(1)[:, None, None] ** 2 / radiometer**2
    )

    # Here comes the different diagnostic data that is calculated
    # Obsid
    insert_data_in_array(data, obsid, "obsid")

    # Scanid
    insert_data_in_array(data, scanid, "scanid")

    # MJD
    scan_mjd = 0.5 * (mjd[0] + mjd[-1])
    insert_data_in_array(data, scan_mjd, "mjd")

    # night
    hours = (scan_mjd * 24 - 7) % 24
    close_to_night = np.minimum(np.abs(2.0 - hours), np.abs(26.0 - hours))
    insert_data_in_array(data, close_to_night, "night")

    # sidereal time in degrees (up to a phase)
    insert_data_in_array(data, get_sid(scan_mjd), "sidereal")

    # By default, no errors.
    insert_data_in_array(data, 0, "acceptmod_error")

    # Mean az/el per feed
    mean_el = np.zeros((n_det, n_sb))
    mean_az = np.zeros((n_det, n_sb))

    # mean_az[:, :] = np.mean(point_tel[:, :, 0], axis=1)[:, None]
    mean_az[:, :] = (
        np.arctan2(
            np.mean(np.sin(point_tel[:, :, 0] * np.pi / 180), axis=1),
            np.mean(np.cos(point_tel[:, :, 0] * np.pi / 180), axis=1),
        )[:, None]
        * 180
        / np.pi
    )
    mean_az[:, :] = (mean_az[:, :] + 360) % 360
    mean_el[:, :] = np.mean(point_tel[:, :, 1], axis=1)[:, None]

    insert_data_in_array(data, mean_az, "az")
    insert_data_in_array(data, mean_el, "el")

    # chi2
    chi2_sb = np.zeros((*chi2.shape[:2],))
    for ifeed in range(chi2.shape[0]):
        for isb in range(chi2.shape[1]):
            chi2_sb[ifeed, isb] = np.nansum(chi2[ifeed, isb, mask[ifeed, isb] != 0])
    n_freq_sb = np.nansum(mask, axis=2)
    wh = np.where(n_freq_sb != 0.0)
    chi2_sb[wh] = chi2_sb[wh] / np.sqrt(n_freq_sb[wh])
    wh = np.where(n_freq_sb == 0.0)
    chi2_sb[wh] = np.nan
    insert_data_in_array(data, chi2_sb, "chi2")

    # acceptrate
    insert_data_in_array(data, acc, "acceptrate")

    # acceptrate specific
    insert_data_in_array(data, acc_specific, "acceptrate_specific")

    # azimuth binning
    nbins = 15  ##### azimuth bins
    full_az_chi2 = np.zeros((n_det, n_sb))
    max_az_chi2 = np.zeros((n_det, n_sb))
    med_az_chi2 = np.zeros((n_det, n_sb))
    full_az_chi2[:] = np.nan
    max_az_chi2[:] = np.nan
    med_az_chi2[:] = np.nan
    az = point_tel[:, :, 0]
    for i in range(n_det):
        for j in range(n_sb):
            if acc[i, j]:
                freq_chi2 = np.zeros(n_freq)
                for k in range(n_freq):
                    if mask[i, j, k]:
                        _az = az[i, temporal_mask[i]]
                        _tod = tod[i, j, k, temporal_mask[i]]
                        histsum, bins = np.histogram(
                            _az, bins=nbins, weights=(_tod / sigma0[i, j, k])
                        )
                        nhit = np.histogram(_az, bins=nbins)[0]
                        normhist = histsum / nhit * np.sqrt(nhit)

                        # if i == 15 and j == 3 and k == 24:
                        #     print(scanid)
                        #     plt.errorbar(bins[1:], normhist, yerr=1/np.sqrt(nhit), fmt='-o')
                        #     plt.show()
                        freq_chi2[k] = (np.sum(normhist**2) - nbins) / np.sqrt(
                            2 * nbins
                        )
                        # if freq_chi2[k] > 4.0:
                        #     file = open('diag_az_bins.txt', 'a')
                        #     print(scanid, i+1, j+1, k+1, freq_chi2[k], scan_mjd, mean_az, mean_el,
                        #           chi2[i,j,k], chi2_sb[i,j], tsys[i,j,k], feat, az_amp_lowres[i,j,k],
                        #           az_amp_sb[i,j], np.argmax(normhist ** 2),
                        #           file=file)
                        #     file.close()
                full_az_chi2[i, j] = np.sum(freq_chi2) / np.sqrt(np.sum(mask[i, j]))
                max_az_chi2[i, j] = np.max(freq_chi2)
                med_az_chi2[i, j] = np.median(freq_chi2)
    insert_data_in_array(data, full_az_chi2, "az_chi2")
    insert_data_in_array(data, max_az_chi2, "max_az_chi2")
    insert_data_in_array(data, med_az_chi2, "med_az_chi2")

    # featurebit
    insert_data_in_array(data, feat, "fbit")

    # az-amplitude
    insert_data_in_array(data, az_amp_sb, "az_amp")

    # el-amplitude
    insert_data_in_array(data, el_amp_sb, "el_amp")

    # number of spikes, jumps, and anomalies
    insert_data_in_array(data, n_spikes_sb, "n_spikes")
    insert_data_in_array(data, n_jumps_sb, "n_jumps")
    insert_data_in_array(data, n_anom_sb, "n_anomalies")

    # number of nans
    where = mask_sb_sum > 0
    # n_nan_sb = np.zeros_like(mask_sb_sum)
    # n_nan_sb[where] = (n_nan * mask_full).sum(2)[where] / mask_sb_sum[where]

    # insert_data_in_array(data, n_nan_sb, 'n_nan')

    # tsys averaged over sb
    insert_data_in_array(data, tsys_sb, "tsys")

    # pca modes
    insert_data_in_array(data, npca, "npca")
    insert_data_in_array(data, npcaf, "npcaf")
    insert_data_in_array(data, ampl[0], "pca1")
    insert_data_in_array(data, ampl[1], "pca2")
    insert_data_in_array(data, ampl[2], "pca3")
    insert_data_in_array(data, ampl[3], "pca4")
    insert_data_in_array(data, pcaf_ampl[0], "pcf1")
    insert_data_in_array(data, pcaf_ampl[1], "pcf2")
    insert_data_in_array(data, np.sum(ampl + pcaf_ampl, axis=0), "pcsm")

    # Observerlog blacklisting
    obslog_blacklist = np.load(observerlog_blacklist_filepath)
    blacklisted = obslog_blacklist[obsid]
    insert_data_in_array(data, blacklisted, "blacklisted")

    # weather statistic
    try:
        weather = np.loadtxt(weather_filepath)
        weather = weather[np.where(np.isclose(obsid, weather))[0]]
        ten_min_in_mjd = 1 / 24.0 / 6.0

        i_start = int((mjd[0] - weather[0, 3]) // ten_min_in_mjd)
        i_end = int((mjd[-1] - weather[0, 3]) // ten_min_in_mjd)

        n_chunks = len(weather[:, 2])
        i_start = min(i_start, n_chunks - 1)
        i_end = min(i_end, n_chunks - 1)

        forecast = max(weather[i_start, 2], weather[i_end, 2])
    except IndexError:
        # no weather data for this obsid
        # print('no weather data for obsid:', obsid)
        forecast = np.nan
        # insert_data_in_array(data, 1, 'acceptmod_error')
    insert_data_in_array(data, forecast, "weather")

    # add kurtosis etc of data histogram
    kurtosis = np.zeros((n_det, n_sb))
    skewness = np.zeros((n_det, n_sb))

    for i in range(n_det):
        for j in range(n_sb):
            if acc[i, j]:
                where = np.where(mask[i, j] > 0.0)

                normtod = (tod[i, j] / sigma0[i, j, :, None])[where].flatten()
                normtod = normtod[normtod != 0]
                kurtosis[i, j] = stats.kurtosis(normtod)
                skewness[i, j] = stats.skew(normtod)

    insert_data_in_array(data, kurtosis, "kurtosis")
    insert_data_in_array(data, skewness, "skewness")

    # ps_chi2
    ra = point_radec[:, :, 0]
    dec = point_radec[:, :, 1]

    centre = [
        (np.max(ra[0]) + np.min(ra[0])) / 2,
        (np.max(dec[0]) + np.min(dec[0])) / 2,
    ]

    d_dec = 8.0 / 60
    d_ra = d_dec / np.cos(centre[1] / 180 * np.pi)  # arcmin

    n_pix = 16

    ra_bins2 = np.linspace(
        centre[0] - d_ra * n_pix / 2, centre[0] + d_ra * n_pix / 2, n_pix + 1
    )
    dec_bins2 = np.linspace(
        centre[1] - d_dec * n_pix / 2, centre[1] + d_dec * n_pix / 2, n_pix + 1
    )

    if feat == 128:
        field_centre = [np.mean(ra[0]), np.mean(dec[0])]
        ra_grid = map_grid[0] / np.cos(field_centre[1] * np.pi / 180) + field_centre[0]
        dec_grid = map_grid[1] + field_centre[1]
    else:
        ra_grid = map_grid[0]
        dec_grid = map_grid[1]
    # ra = dx / np.cos(field_centre[1] * np.pi / 180) + field_centre[0]
    # dec = dx + field_centre[1]

    # map_grid = np.array([ra, dec])

    indices = np.zeros((n_det, 2, 2)).astype(int)
    ps_chi2 = np.zeros((n_det, n_sb))
    ps_chi2[:] = np.nan
    map_list = [[None for _ in range(n_sb)] for _ in range(n_det)]
    for i in range(n_det):
        indices[i, 0, :] = np.digitize((np.min(ra[i]), np.max(ra[i])), ra_grid)
        indices[i, 1, :] = np.digitize((np.min(dec[i]), np.max(dec[i])), dec_grid)
        # prevent overshooting
        indices[i, 0, 0] = max(1, indices[i, 0, 0])
        indices[i, 0, 1] = max(
            min(len(ra_grid) - 1, indices[i, 0, 1]), indices[i, 0, 0]
        )
        indices[i, 1, 0] = max(1, indices[i, 1, 0])
        indices[i, 1, 1] = max(
            min(len(dec_grid) - 1, indices[i, 1, 1]), indices[i, 1, 0]
        )

        ra_bins = ra_grid[indices[i, 0, 0] - 1 : indices[i, 0, 1] + 1]
        dec_bins = dec_grid[indices[i, 1, 0] - 1 : indices[i, 1, 1] + 1]
        # print(indices[0])
        # print(map_grid)
        # print(ra_bins)
        # print(dec_bins)
        # sys.exit()
        if (len(ra_bins) <= 1) or (len(dec_bins) <= 1):
            continue

        if len(dec_bins) - 1 != indices[i, 1, 1] - indices[i, 1, 0] + 1:
            print(indices[i])
            print(dec_bins)
            print(len(dec_bins))
            print(dec_grid)
            print(len(dec_grid))
            print(dec[i])
            # sys.exit(1)

        for j in range(n_sb):  ### should not need to be done per sideband.
            if acc[i, j]:
                map, nhit = make_map(
                    ra[i], dec[i], ra_bins, dec_bins, tod[i, j], mask[i, j]
                )
                where = np.where(nhit > 0)
                rms = np.zeros_like(nhit)
                rms[where] = (sigma0[i, j][None, None, :] / np.sqrt(nhit))[where]
                # if i == 0 and j == 0:
                # print(f"{scanid:9d}, {ra[i].min():2f}, {ra[i].max():.2f}, {dec[i].min():.2f}, {dec[i].max():.2f}, {ra_bins.shape[0]:3d}, {dec_bins.shape[0]:3d}, {ra_bins[0]:.2f}, {ra_bins[-1]:.2f}, {dec_bins[0]:.2f}, {dec_bins[-1]:.2f}, {np.nanmin(rms[rms!=0]):.5f}, {np.nanmax(nhit):.0f}")
                # print(np.nanstd((tod[i, j, :, :] / sigma0[i, j, :, None]).flatten()))
                # print(np.std(map[where] / rms[where]))
                map_list[i][j] = [map, rms]
                ps_chi2[i, j], Pk, ps_mean, ps_std, transfer, map, rms = get_sb_ps(
                    ra[0],
                    dec[0],
                    ra_bins2,
                    dec_bins2,
                    tod[i, j],
                    mask[i, j],
                    sigma0[i, j],
                    d_dec,
                )
                # np.save(f"data_test_WN/{obsid_info.scans[l]}_ps_chi2.npy", ps_chi2)
                # np.save(f"data_test_WN/{obsid_info.scans[l]}_ps_map.npy", map)
                # np.save(f"data_test_WN/{obsid_info.scans[l]}_ps_map_rms.npy", rms)
                # np.save(f"data_test_WN/{obsid_info.scans[l]}_ps_misc.npy", np.array([n_k, d_th, dz]))

    # np.save('ps_chi2_scan', ps_chi2)
    insert_data_in_array(data, ps_chi2, "ps_chi2")

    # add length of scan
    duration = (mjd[-1] - mjd[0]) * 24 * 60  # in minutes
    insert_data_in_array(data, duration, "scan_length")

    # saddlebags
    saddlebags = np.zeros((n_det, n_sb))
    saddlebags[(0, 3, 4, 11, 12), :] = 1  # feeds 1, 4, 5, 13, 14
    saddlebags[(5, 13, 14, 15, 16), :] = 2  # feeds 6, 14, 15, 16, 17
    saddlebags[(1, 6, 17, 18, 19), :] = 3  # feeds 2, 7, 18, 19, (20)
    saddlebags[(2, 7, 8, 9, 10), :] = 4  # feeds 3, 8, 9, 10, 11
    insert_data_in_array(data, saddlebags, "saddlebag")

    # add one over f of polyfilter components
    sigma_poly = np.zeros((n_det, n_sb, 2))
    fknee_poly = np.zeros((n_det, n_sb, 2))
    alpha_poly = np.zeros((n_det, n_sb, 2))
    sigma_poly[:] = np.nan
    fknee_poly[:] = np.nan
    alpha_poly[:] = np.nan
    for i in range(n_det):
        for j in range(n_sb):
            if acc[i, j]:
                for l in range(2):
                    sigma_poly[i, j, l], fknee_poly[i, j, l], alpha_poly[i, j, l] = (
                        get_noise_params(tod_poly[i, j, l])
                    )
                    if np.isinf(sigma_poly[i, j, l]):
                        pass
                        # print('unable to fit noise params', scanid, i, j, l)
                    elif np.isnan(sigma_poly[i, j, l]):
                        print("nan in timestream", scanid, i, j, l)

    insert_data_in_array(data, sigma_poly[:, :, 0], "sigma_poly0")
    insert_data_in_array(data, fknee_poly[:, :, 0], "fknee_poly0")
    insert_data_in_array(data, alpha_poly[:, :, 0], "alpha_poly0")
    insert_data_in_array(data, sigma_poly[:, :, 1], "sigma_poly1")
    insert_data_in_array(data, fknee_poly[:, :, 1], "fknee_poly1")
    insert_data_in_array(data, alpha_poly[:, :, 1], "alpha_poly1")

    # sb_mean
    power_mean = np.zeros((n_det, n_sb))
    sigma_mean = np.zeros((n_det, n_sb))
    fknee_mean = np.zeros((n_det, n_sb))
    alpha_mean = np.zeros((n_det, n_sb))
    power_mean[:] = np.nan
    sigma_mean[:] = np.nan
    fknee_mean[:] = np.nan
    alpha_mean[:] = np.nan
    for i in range(n_det):
        for j in range(n_sb):
            if acc[i, j]:
                power_mean[i, j] = np.mean(sb_mean[i, j])
                sigma_mean[i, j], fknee_mean[i, j], alpha_mean[i, j] = get_noise_params(
                    sb_mean[i, j]
                )
                if np.isinf(sigma_mean[i, j]):
                    pass
                    # print('unable to fit noise params', scanid, i, j)
                elif np.isnan(sigma_mean[i, j]):
                    print(np.argwhere(np.isnan(sb_mean[i, j])))
                    print("nan in timestream", scanid, i, j)

    insert_data_in_array(data, power_mean[:, :], "power_mean")
    insert_data_in_array(data, sigma_mean[:, :], "sigma_mean")
    insert_data_in_array(data, fknee_mean[:, :], "fknee_mean")
    insert_data_in_array(data, alpha_mean[:, :], "alpha_mean")

    # Housekeeping data
    insert_data_in_array(data, airtemp, "airtemp")
    insert_data_in_array(data, dewtemp, "dewtemp")
    insert_data_in_array(data, humidity, "humidity")
    insert_data_in_array(data, pressure, "pressure")
    insert_data_in_array(data, rain, "rain")
    insert_data_in_array(data, winddir, "winddir")
    insert_data_in_array(data, windspeed, "windspeed")

    # sun and moon position
    mean_el = mean_el[:, 0]
    mean_az = mean_az[:, 0]

    moon_dist = np.zeros((n_det, n_sb))
    moon_angle = np.zeros((n_det, n_sb))
    moon_central_sl = np.zeros((n_det, n_sb))
    moon_outer_sl = np.zeros((n_det, n_sb))

    sun_dist = np.zeros((n_det, n_sb))
    sun_angle = np.zeros((n_det, n_sb))
    sun_central_sl = np.zeros((n_det, n_sb))
    sun_outer_sl = np.zeros((n_det, n_sb))

    sun_elevation = np.zeros((n_det, n_sb))

    with solar_system_ephemeris.set("builtin"):
        loc = coord.EarthLocation.of_site("OVRO")
        time = Time(scan_mjd, format="mjd")
        pole = np.array([mean_el, mean_az])
        aa = AltAz(location=loc, obstime=time)

        sun = get_body("sun", time, loc)
        cs = sun.transform_to(aa)
        sun_elevation[:, :] = cs.alt.deg

        lat, lon = move_to_frame(pole, [cs.alt.deg, cs.az.deg])
        theta_sun = 90 - lat
        phi_sun = lon

        sun_dist[:, :] = theta_sun[:, None]
        sun_angle[:, :] = phi_sun[:, None]
        sun_angle_mod90 = sun_angle % 90
        sun_central_sl = 1.0 * (sun_dist < 40) + 1.0 * (sun_dist < 30)
        cond_1 = (sun_dist > 58.0) * (sun_dist < 75.0) * (sun_angle_mod90 > 75.0)
        cond_2 = (sun_dist > 58.0) * (sun_dist < 75.0) * (sun_angle_mod90 < 15.0)
        cond_3 = (sun_dist > 63.0) * (sun_dist < 70.0) * (sun_angle_mod90 > 82.0)
        cond_4 = (sun_dist > 63.0) * (sun_dist < 70.0) * (sun_angle_mod90 < 8.0)
        sun_outer_sl = (
            1.0 * cond_1 + 1.0 * cond_2 + 1.0 * cond_3 + 1.0 * cond_4
        )  # can never be more than 2.0

        moon = get_body("moon", time, loc)
        cm = moon.transform_to(aa)

        lat, lon = move_to_frame(pole, [cm.alt.deg, cm.az.deg])
        theta_moon = 90 - lat
        phi_moon = lon

        moon_dist[:, :] = theta_moon[:, None]
        moon_angle[:, :] = phi_moon[:, None]
        moon_angle_mod90 = moon_angle % 90
        moon_central_sl = 1.0 * (moon_dist < 40) + 1.0 * (moon_dist < 30)
        cond_1 = (moon_dist > 58.0) * (moon_dist < 75.0) * (moon_angle_mod90 > 75.0)
        cond_2 = (moon_dist > 58.0) * (moon_dist < 75.0) * (moon_angle_mod90 < 15.0)
        cond_3 = (moon_dist > 63.0) * (moon_dist < 70.0) * (moon_angle_mod90 > 82.0)
        cond_4 = (moon_dist > 63.0) * (moon_dist < 70.0) * (moon_angle_mod90 < 8.0)
        moon_outer_sl = (
            1.0 * cond_1 + 1.0 * cond_2 + 1.0 * cond_3 + 1.0 * cond_4
        )  # can never be more than 2.0

    insert_data_in_array(data, moon_dist, "moon_dist")
    insert_data_in_array(data, moon_angle, "moon_angle")
    insert_data_in_array(data, moon_central_sl, "moon_cent_sl")
    insert_data_in_array(data, moon_outer_sl, "moon_outer_sl")
    insert_data_in_array(data, sun_dist, "sun_dist")
    insert_data_in_array(data, sun_angle, "sun_angle")
    insert_data_in_array(data, sun_central_sl, "sun_cent_sl")
    insert_data_in_array(data, sun_outer_sl, "sun_outer_sl")

    insert_data_in_array(data, sun_elevation, "sun_el")

    mean_ra = np.mean(ra, axis=1)
    mean_dec = np.mean(dec, axis=1)

    # Ignoring first sidelobe because it always points to the ground. 
    # We only care about the far sidelobes in the sky here.
    
    sidelobe_coord = get_farsidelobe_altaz(mean_ra, mean_dec, aa, sidelobe_angle=65)[1:]

    sl2_lon = np.ones((n_det, n_sb))
    sl3_lon = np.ones((n_det, n_sb))
    sl4_lon = np.ones((n_det, n_sb))

    sl2_lat = np.ones((n_det, n_sb))
    sl3_lat = np.ones((n_det, n_sb))
    sl4_lat = np.ones((n_det, n_sb))

    sl2_lon = sl2_lon * sidelobe_coord[0].az.radian[:, None]
    sl3_lon = sl3_lon * sidelobe_coord[1].az.radian[:, None]
    sl4_lon = sl4_lon * sidelobe_coord[2].az.radian[:, None]

    sl2_lat = sl2_lat * sidelobe_coord[0].alt.radian[:, None]
    sl3_lat = sl3_lat * sidelobe_coord[1].alt.radian[:, None]
    sl4_lat = sl4_lat * sidelobe_coord[2].alt.radian[:, None] 


    sun_dist_sl2 = np.rad2deg(
        coord.angular_separation(sl2_lon, sl2_lat, cs.az.radian, cs.alt.radian)
    )
    sun_dist_sl3 = np.rad2deg(
        coord.angular_separation(sl3_lon, sl3_lat, cs.az.radian, cs.alt.radian)
    )
    sun_dist_sl4 = np.rad2deg(
        coord.angular_separation(sl4_lon, sl4_lat, cs.az.radian, cs.alt.radian)
    )


    moon_dist_sl2 = np.rad2deg(
        coord.angular_separation(sl2_lon, sl2_lat, cm.az.radian, cm.alt.radian)
    )
    moon_dist_sl3 = np.rad2deg(
        coord.angular_separation(sl3_lon, sl3_lat, cm.az.radian, cm.alt.radian)
    )
    moon_dist_sl4 = np.rad2deg(
        coord.angular_separation(sl4_lon, sl4_lat, cm.az.radian, cm.alt.radian)
    )

    insert_data_in_array(data, sun_dist_sl2, "sun_dist_sl2")
    insert_data_in_array(data, sun_dist_sl3, "sun_dist_sl3")
    insert_data_in_array(data, sun_dist_sl4, "sun_dist_sl4")

    insert_data_in_array(data, moon_dist_sl2, "moon_dist_sl2")
    insert_data_in_array(data, moon_dist_sl3, "moon_dist_sl3")
    insert_data_in_array(data, moon_dist_sl4, "moon_dist_sl4")

    sidelobe_coord_galactic = [c.transform_to("galactic") for c in sidelobe_coord]

    galaxy_sl2_lon = np.ones((n_det, n_sb))
    galaxy_sl3_lon = np.ones((n_det, n_sb))
    galaxy_sl4_lon = np.ones((n_det, n_sb))

    galaxy_sl2_lat = np.ones((n_det, n_sb))
    galaxy_sl3_lat = np.ones((n_det, n_sb))
    galaxy_sl4_lat = np.ones((n_det, n_sb))

    galaxy_sl2_lon = galaxy_sl2_lon * sidelobe_coord_galactic[0].l.degree[:, None]
    galaxy_sl3_lon = galaxy_sl3_lon * sidelobe_coord_galactic[1].l.degree[:, None]
    galaxy_sl4_lon = galaxy_sl4_lon * sidelobe_coord_galactic[2].l.degree[:, None]

    galaxy_sl2_lat = galaxy_sl2_lat * sidelobe_coord_galactic[0].b.degree[:, None]
    galaxy_sl3_lat = galaxy_sl3_lat * sidelobe_coord_galactic[1].b.degree[:, None]
    galaxy_sl4_lat = galaxy_sl4_lat * sidelobe_coord_galactic[2].b.degree[:, None]

    galactic_center_dist_sl2 = np.rad2deg(
        coord.angular_separation(
            np.deg2rad(galaxy_sl2_lon), np.deg2rad(galaxy_sl2_lat), 0, 0
        )
    )
    galactic_center_dist_sl3 = np.rad2deg(
        coord.angular_separation(
            np.deg2rad(galaxy_sl3_lon), np.deg2rad(galaxy_sl3_lat), 0, 0
        )
    )
    galactic_center_dist_sl4 = np.rad2deg(
        coord.angular_separation(
            np.deg2rad(galaxy_sl4_lon), np.deg2rad(galaxy_sl4_lat), 0, 0
        )
    )

    insert_data_in_array(data, galaxy_sl2_lat, "galaxy_sl2_lat")
    insert_data_in_array(data, galaxy_sl3_lat, "galaxy_sl3_lat")
    insert_data_in_array(data, galaxy_sl4_lat, "galaxy_sl4_lat")

    insert_data_in_array(data, galactic_center_dist_sl2, "galactic_center_dist_sl2")
    insert_data_in_array(data, galactic_center_dist_sl3, "galactic_center_dist_sl3")
    insert_data_in_array(data, galactic_center_dist_sl4, "galactic_center_dist_sl4")

    
    galactic_sl_signal = np.array([read_off_galactic_emission(sl) for sl in sidelobe_coord_galactic])
    galactic_sl_signal = np.sum(galactic_sl_signal, axis=0)[:, None] * np.ones((n_det, n_sb))
    insert_data_in_array(data, galactic_sl_signal, "galactic_sl_signal")
    


    ### perhaps a ps_xy and ps_z to distinguish frequency residuals from angular ones

    filename = (
        "/mn/stornext/d22/cmbco/comap/d16/protodir/sw_complete_" + fieldname + ".h5"
    )
    i_scan = int(str(scanid)[-2:]) - 2  # goes from 0 to n_scan
    # print(scanid, i_scan)
    n_sw = 14
    sw_array = np.zeros((n_det, n_sw, n_sb))
    try:
        with h5py.File(filename, mode="r") as my_file:
            sw = my_file["%07i/sw_stats" % obsid][()][:, i_scan]
        sw_array[:, :, :] = sw[:, :, None]
    except:
        # print('problems with standing waves')
        sw_array[:, :, :] = np.nan

    for i in range(n_sw):
        sw_str = "sw_%02i" % (i + 1)
        insert_data_in_array(data, sw_array[:, i, :], sw_str)

    ######## Here you can add new statistics  ##########

    return data, [map_list, indices]


def move_to_frame(ang_cent, ang):
    # ang = {theta, phi}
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
    tod = tod[:-20]
    if not np.isfinite(np.mean(tod)):
        tod = pad_nans(tod)
    dt = 1 / samprate  # seconds

    n = len(tod)
    freq = fft.rfftfreq(n, dt)
    p = np.abs(fft.rfft(tod)) ** 2 / (n)
    bins = np.logspace(-2, 1, 20)
    nmodes = np.histogram(freq, bins=bins)[0]
    bin_freqs = np.histogram(freq, bins=bins, weights=freq)[0] / nmodes
    ps = np.histogram(freq, bins=bins, weights=p)[0] / nmodes

    sigma0 = np.std(tod[1:] - tod[:-1]) / np.sqrt(2)

    def one_over_f(freq, alpha, fknee):
        return sigma0**2 * (1.0 + (freq / fknee) ** alpha)

    try:
        p0 = (-2, 5)

        popt, pcov = curve_fit(
            one_over_f, bin_freqs, ps, p0=p0, sigma=ps / np.sqrt(nmodes)
        )
        alpha = popt[0]
        fknee = popt[1]
    except:
        try:
            a = -1  # solve for alpha
            p0 = (a, 10)

            popt, pcov = curve_fit(
                one_over_f, bin_freqs, ps, p0=p0, sigma=ps / np.sqrt(nmodes)
            )
            alpha = popt[0]
            fknee = popt[1]
        except:
            return np.inf, np.inf, np.inf
    #     print('unable to fit noise parameters')
    #     print(ps)
    #     # return np.nan, np.nan, np.nan
    #     p0 = (-1, 10)
    #     plt.loglog(freq, p)
    #     plt.loglog(freq, sigma0 ** 2 + 0.0 * freq)
    #     plt.loglog(bin_freqs, ps)
    #     plt.loglog(bin_freqs, one_over_f(bin_freqs, *p0), 'g--', label='fit: alpha=%5.3f, fknee=%5.3f' % tuple(p0))
    #     plt.show()
    #     popt, pcov = curve_fit(one_over_f, bin_freqs, ps, p0=p0, sigma=ps/np.sqrt(nmodes))
    #     sys.exit()
    #     #
    return sigma0, fknee, alpha


class ObsidData:
    def __init__(self):
        pass


def get_scan_data(params, fields, fieldname, paralellize=True):
    WORK_TAG = 1
    DIE_TAG = 2

    if rank == 0:
        l2_path = params.level2_dir
        n_freqs = params.decimation_freqs
        field = fields[fieldname]
        tot_scans = field[2]
        n_feeds = 20
        n_sb = 4
        n_stats = len(stats_list)

        scan_list = np.zeros((tot_scans), dtype=np.int32)
        scan_data = np.zeros((tot_scans, n_feeds, n_sb, n_stats), dtype=np.float32)

        i_scan = 0
        obsid_infos = []
        for obsid in field[0]:
            scans = field[1][obsid]
            n_scans = len(scans)
            obsid_info = ObsidData()
            obsid_info.scans = scans
            obsid_info.n_freqs = n_freqs
            obsid_info.field = fieldname
            obsid_info.l2_path = l2_path
            obsid_infos.append(obsid_info)
            i_scan += n_scans

        n_tasks = len(obsid_infos)
        print(f"Total of {n_tasks} tasks (obsids).")
        i_scan = 0
        tasks_done = 0
        tasks_started = 0
        proc_order = np.arange(1, Nproc)
        np.random.shuffle(proc_order)

        progress_bar = tqdm(total=n_tasks, ncols=80)
        for iproc in range(Nproc - 1):
            comm.send(obsid_infos[tasks_started], dest=proc_order[iproc], tag=WORK_TAG)
            tasks_started += 1
            if (
                tasks_started == n_tasks
            ):  # If we have more processes than tasks, kill the rest, and break the task-assigment loop.
                for iirank in range(iproc, Nproc - 1):
                    comm.send(-1, dest=proc_order[iirank], tag=DIE_TAG)
                break
            if params.distributed_starting:
                time.sleep(0.5)
            time.sleep(0.01)

        while tasks_started < n_tasks:
            status = MPI.Status()
            scan_data_list = comm.recv(source=MPI.ANY_SOURCE, status=status)
            tasks_done += 1
            workerID = status.Get_source()
            comm.send(obsid_infos[tasks_started], dest=workerID, tag=WORK_TAG)
            tasks_started += 1
            n_scans = len(scan_data_list)
            scan_data[i_scan : i_scan + n_scans] = scan_data_list
            scan_list[i_scan : i_scan + n_scans] = [
                int(scaninfo[0, 0, 1]) for scaninfo in scan_data_list
            ]
            i_scan += n_scans
            progress_bar.update(1)

        while tasks_done < n_tasks:
            status = MPI.Status()
            scan_data_list = comm.recv(source=MPI.ANY_SOURCE, status=status)
            tasks_done += 1
            workerID = status.Get_source()
            n_scans = len(scan_data_list)
            scan_data[i_scan : i_scan + n_scans] = scan_data_list
            scan_list[i_scan : i_scan + n_scans] = [
                int(scaninfo[0, 0, 1]) for scaninfo in scan_data_list
            ]
            i_scan += n_scans
            progress_bar.update(1)
            workerID = status.Get_source()
            comm.send(-1, dest=workerID, tag=DIE_TAG)
            time.sleep(0.01)

        for iproc in range(1, Nproc):
            comm.send(-1, dest=iproc, tag=DIE_TAG)

        # print(scan_data.shape)
        # print(scan_data[0,0,0])
        # scan_idx_in_scanid = np.argwhere(stats_list == "scanid")[0]
        # print("Finalizing MPI section.")
        # for iscan in range(tot_scans):
        #     scan_data[iscan] = scan_data[iscan,0,0,1]

        # print(scan_data.shape)
        # print(scan_data[0,0,0])

    else:
        while True:
            status = MPI.Status()
            obsid_info = comm.recv(source=0, tag=MPI.ANY_TAG, status=status)
            if status.Get_tag() == DIE_TAG:
                break
            scan_data_list = get_obsid_data(obsid_info)
            comm.send(scan_data_list, dest=0)

    if rank == 0:
        sort_idxs = np.argsort(scan_list)
        scan_list = scan_list[sort_idxs]
        scan_data = scan_data[sort_idxs]
        return scan_list, scan_data
    else:
        return None, None


def get_obsid_data(obsid_info):
    scans = obsid_info.scans
    fieldname = obsid_info.field
    l2_path = obsid_info.l2_path
    n_freqs = obsid_info.n_freqs

    ## set up map grid
    info = patch_info[fieldname]
    if fieldname == "NCP":
        field_centre = [0, 0]
    else:
        field_centre = np.array(info[:2]).astype(float)
    map_radius = int(info[2])  # degrees
    pix_side = int(info[4]) * 4  # 8 arcmin

    dx = np.linspace(-map_radius, map_radius, map_radius * 60 // pix_side + 1)
    ra = dx / np.cos(field_centre[1] * np.pi / 180) + field_centre[0]
    dec = dx + field_centre[1]

    map_grid = np.array([ra, dec])
    # print(map_grid)

    n_scans = len(scans)
    n_stats = len(stats_list)
    n_feeds = 20
    n_sb = 4
    scan_data = np.zeros((n_scans, n_feeds, n_sb, n_stats), dtype=np.float32)
    maps = []
    i_scan = 0
    for scanid in scans:
        filepath = (
            os.path.join(l2_path, fieldname) + "/" + fieldname + "_0" + scanid + ".h5"
        )
        # filepath = l2_path + '/' + fieldname + '_0' + scanid + '.h5'
        data, map = get_scan_stats(filepath, map_grid)
        scan_data[i_scan] = data
        maps.append(map)
        i_scan += 1

    (
        ps_s_sb_chi2,
        ps_s_feed_chi2,
        ps_s_chi2,
        ps_o_sb_chi2,
        ps_o_feed_chi2,
        ps_o_chi2,
        ps_z_s_sb_chi2,
        ps_xy_s_sb_chi2,
    ) = get_power_spectra(maps, map_grid, n_freqs, obsid_info)

    insert_data_in_array(scan_data, ps_s_sb_chi2, "ps_s_sb_chi2", obsid=True)
    insert_data_in_array(scan_data, ps_s_feed_chi2, "ps_s_feed_chi2", obsid=True)
    insert_data_in_array(scan_data, ps_s_chi2, "ps_s_chi2", obsid=True)
    insert_data_in_array(scan_data, ps_o_sb_chi2, "ps_o_sb_chi2", obsid=True)
    insert_data_in_array(scan_data, ps_o_feed_chi2, "ps_o_feed_chi2", obsid=True)
    insert_data_in_array(scan_data, ps_o_chi2, "ps_o_chi2", obsid=True)

    insert_data_in_array(scan_data, ps_z_s_sb_chi2, "ps_z_s_sb_chi2", obsid=True)
    insert_data_in_array(scan_data, ps_xy_s_sb_chi2, "ps_xy_s_sb_chi2", obsid=True)

    ## [map_list, indices]
    # ## map_list[i][j] = [map, rms]
    # print('exiting')
    # sys.exit()
    return scan_data


def get_power_spectra(maps, map_grid, n_freqs, obsid_info):
    if int(obsid_info.scans[0][:-2]) > 28500:
        is_slow = True
    else:
        is_slow = False
    n_feeds = 20
    n_sb = 4
    n_k = 10
    n_scans = len(maps)
    ra, dec = map_grid
    h = 0.7
    deg2Mpc = 76.22 / h
    GHz2Mpc = 699.62 / h * (1 + 2.9) ** 2 / 115

    d_dec = dec[1] - dec[0]
    d_th = d_dec * deg2Mpc

    dz = 32.2e-3 * GHz2Mpc

    ps_s_sb_chi2 = np.zeros((n_scans, n_feeds, n_sb))
    ps_s_feed_chi2 = np.zeros((n_scans, n_feeds, n_sb))
    ps_s_chi2 = np.zeros((n_scans, n_feeds, n_sb))
    # ps_s_stackp_chi2 = np.zeros((n_scans, n_feeds, n_sb))
    # ps_s_stackfp_chi2 = np.zeros((n_scans, n_feeds, n_sb))
    ps_o_sb_chi2 = np.zeros((n_scans, n_feeds, n_sb))
    ps_o_feed_chi2 = np.zeros((n_scans, n_feeds, n_sb))
    ps_o_chi2 = np.zeros((n_scans, n_feeds, n_sb))

    ps_xy_s_sb_chi2 = np.zeros((n_scans, n_feeds, n_sb))
    ps_z_s_sb_chi2 = np.zeros((n_scans, n_feeds, n_sb))

    # ps_o_stackp_chi2 = np.zeros((n_scans, n_feeds, n_sb))
    # ps_o_stackfp_chi2 = np.zeros((n_scans, n_feeds, n_sb))
    sum_obsid = np.zeros(
        (len(ra) - 1, len(dec) - 1, n_sb, n_freqs)
    )  # np.zeros((len(ra), len(dec), 64))
    div_obsid = np.zeros_like(sum_obsid)
    sum_sb_obsid = np.zeros(
        (n_feeds, len(ra) - 1, len(dec) - 1, n_sb, n_freqs)
    )  # np.zeros((len(ra), len(dec), 64))
    div_sb_obsid = np.zeros_like(sum_sb_obsid)
    ind_feed = []  # np.zeros((n_scans, n_feeds, 2, 2)).astype(int)
    accepted = np.zeros((n_scans, n_feeds, n_sb))
    for l in range(n_scans):  # need tests for if a scan is
        map_list, indices = maps[l]
        # if l == 0:
        #     with open('scan1map.pkl','wb') as my_file:
        #         pickle.dump(maps[l],my_file)
        # np.save('scan1map.npy', maps[l])
        sum_scan = np.zeros(
            (len(ra) - 1, len(dec) - 1, n_sb, n_freqs)
        )  # np.zeros((len(ra), len(dec), 64))
        div_scan = np.zeros_like(sum_scan)
        ind_feed.append(indices)
        for i in range(n_feeds):
            # ra_bins = map_grid[0][indices[i, 0, 0] - 1:indices[i, 0, 1] + 1]
            # dec_bins = map_grid[1][indices[i, 1, 0] - 1:indices[i, 1, 1] + 1]
            ind = indices[i]
            # print(indices)
            map_feed = np.zeros(
                (ind[0, 1] - ind[0, 0] + 1, ind[1, 1] - ind[1, 0] + 1, n_sb, n_freqs)
            )  # np.zeros((len(ra), len(dec), 64))
            rms_feed = np.zeros_like(map_feed)
            for j in range(n_sb):
                if not map_list[i][j]:
                    ps_s_sb_chi2[l, i, j] = np.nan
                    ps_z_s_sb_chi2[l, i, j] = np.nan
                    ps_xy_s_sb_chi2[l, i, j] = np.nan
                else:
                    accepted[l, i, j] = 1.0
                    map, rms = map_list[i][
                        j
                    ]  ######### ######################### flip frequencies!! ############################# #################

                    # print(map[:,:,10])
                    # print(rms[:,:,10])
                    ps_s_sb_chi2[l, i, j] = get_ps_chi2(
                        map, rms, n_k, d_th, dz, is_slow=is_slow, name="s_sb"
                    )  # , Pk, ps_mean, ps_std, transfer
                    if len(params.accept_mod_debug_maps_dir) > 0:
                        np.save(
                            f"{params.accept_mod_debug_maps_dir}/{obsid_info.scans[l]}_ps_s_sb_chi2.npy",
                            ps_s_sb_chi2,
                        )
                        np.save(
                            f"{params.accept_mod_debug_maps_dir}/{obsid_info.scans[l]}_ps_s_sb_map.npy",
                            map,
                        )
                        np.save(
                            f"{params.accept_mod_debug_maps_dir}/{obsid_info.scans[l]}_ps_s_sb_map_rms.npy",
                            rms,
                        )
                        np.save(
                            f"{params.accept_mod_debug_maps_dir}/{obsid_info.scans[l]}_ps_s_sb_misc.npy",
                            np.array([n_k, d_th, dz]),
                        )

                    ps_z_s_sb_chi2[l, i, j], ps_xy_s_sb_chi2[l, i, j] = (
                        get_ps_1d2d_chi2(map, rms, n_k, d_th, dz)
                    )
                    if len(params.accept_mod_debug_maps_dir) > 0:
                        np.save(
                            f"{params.accept_mod_debug_maps_dir}/{obsid_info.scans[l]}_ps_z_s_sb_chi2.npy",
                            ps_z_s_sb_chi2,
                        )
                        np.save(
                            f"{params.accept_mod_debug_maps_dir}/{obsid_info.scans[l]}_ps_xy_s_sb_chi2.npy",
                            ps_xy_s_sb_chi2,
                        )
                        np.save(
                            f"{params.accept_mod_debug_maps_dir}/{obsid_info.scans[l]}_ps_z_xy_s_sb_map.npy",
                            map,
                        )
                        np.save(
                            f"{params.accept_mod_debug_maps_dir}/{obsid_info.scans[l]}_ps_z_xy_s_sb_map_rms.npy",
                            rms,
                        )
                        np.save(
                            f"{params.accept_mod_debug_maps_dir}/{obsid_info.scans[l]}_ps_z_xy_s_sb_misc.npy",
                            np.array([n_k, d_th, dz]),
                        )

                    chi2 = ps_s_sb_chi2[l, i, j]
                    # if np.isnan(chi2):
                    #     print("Nan in chi2")
                    #     print(map[np.isnan(map)])
                    #     print(rms[np.isnan(rms)])
                    # sys.exit()
                    map_feed[:, :, j, :] = map
                    rms_feed[:, :, j, :] = rms

                    where = np.where(rms > 0)
                    sum_sb_obsid[
                        i, ind[0, 0] - 1 : ind[0, 1], ind[1, 0] - 1 : ind[1, 1], j, :
                    ][where] += (map[where] / rms[where] ** 2)
                    div_sb_obsid[
                        i, ind[0, 0] - 1 : ind[0, 1], ind[1, 0] - 1 : ind[1, 1], j, :
                    ][where] += (1.0 / rms[where] ** 2)
            if np.sum(accepted[l, i, :]) == 0:
                ps_s_feed_chi2[l, i, :] = np.nan
            else:
                # if ((l == 0) and (i == 0)):
                #     np.save('map_feed.npy', map_feed)
                #     np.save('rms_feed.npy', rms_feed)

                sh = map_feed.shape

                ps_s_feed_chi2[l, i, :] = get_ps_chi2(
                    map_feed.reshape((sh[0], sh[1], n_sb * n_freqs)),
                    rms_feed.reshape((sh[0], sh[1], n_sb * n_freqs)),
                    n_k,
                    d_th,
                    dz,
                    is_feed=True,
                    is_slow=is_slow,
                    name="s_feed",
                )
                if len(params.accept_mod_debug_maps_dir) > 0:
                    np.save(
                        f"{params.accept_mod_debug_maps_dir}/{obsid_info.scans[l]}_ps_s_feed_chi2.npy",
                        ps_s_feed_chi2,
                    )
                    np.save(
                        f"{params.accept_mod_debug_maps_dir}/{obsid_info.scans[l]}_ps_s_feed_map.npy",
                        map_feed.reshape((sh[0], sh[1], n_sb * n_freqs)),
                    )
                    np.save(
                        f"{params.accept_mod_debug_maps_dir}/{obsid_info.scans[l]}_ps_s_feed_map_rms.npy",
                        rms_feed.reshape((sh[0], sh[1], n_sb * n_freqs)),
                    )
                    np.save(
                        f"{params.accept_mod_debug_maps_dir}/{obsid_info.scans[l]}_ps_s_feed_misc.npy",
                        np.array([n_k, d_th, dz]),
                    )
                where = np.where(rms_feed > 0.0)
                sum_scan[
                    indices[i, 0, 0] - 1 : indices[i, 0, 1],
                    indices[i, 1, 0] - 1 : indices[i, 1, 1],
                    :,
                    :,
                ][where] += (
                    map_feed[where] / rms_feed[where] ** 2
                )
                div_scan[
                    indices[i, 0, 0] - 1 : indices[i, 0, 1],
                    indices[i, 1, 0] - 1 : indices[i, 1, 1],
                    :,
                    :,
                ][where] += (
                    1.0 / rms_feed[where] ** 2
                )
        if np.sum(accepted[l, :, :].flatten()) == 0:
            ps_s_chi2[l, :, :] = np.nan
        else:
            map_scan = np.zeros_like(sum_scan)
            rms_scan = np.zeros_like(sum_scan)
            where = np.where(div_scan > 0.0)
            map_scan[where] = sum_scan[where] / div_scan[where]
            rms_scan[where] = np.sqrt(1.0 / div_scan[where])
            sh = map_scan.shape
            map_scan = map_scan.reshape((sh[0], sh[1], n_sb * n_freqs))
            rms_scan = rms_scan.reshape((sh[0], sh[1], n_sb * n_freqs))
            indices = np.ma.masked_equal(indices, 0, copy=False).astype(int)
            min_ind = np.min(
                indices[:, :, 0], axis=0
            )  ## only use the non-masked sidebands
            max_ind = np.max(indices[:, :, 1], axis=0)
            # print(min_ind, max_ind)
            # print(map_scan.shape)
            ps_s_chi2[l, :, :] = get_ps_chi2(
                map_scan[min_ind[0] - 1 : max_ind[0], min_ind[1] - 1 : max_ind[1]],
                rms_scan[min_ind[0] - 1 : max_ind[0], min_ind[1] - 1 : max_ind[1]],
                n_k,
                d_th,
                dz,
                is_feed=True,
                is_slow=is_slow,
                name="s",
            )
            if len(params.accept_mod_debug_maps_dir) > 0:
                np.save(
                    f"{params.accept_mod_debug_maps_dir}/{obsid_info.scans[l]}_ps_s_chi2.npy",
                    ps_s_chi2,
                )
                np.save(
                    f"{params.accept_mod_debug_maps_dir}/{obsid_info.scans[l]}_ps_s_map.npy",
                    map_scan[min_ind[0] - 1 : max_ind[0], min_ind[1] - 1 : max_ind[1]],
                )
                np.save(
                    f"{params.accept_mod_debug_maps_dir}/{obsid_info.scans[l]}_ps_s_map_rms.npy",
                    rms_scan[min_ind[0] - 1 : max_ind[0], min_ind[1] - 1 : max_ind[1]],
                )
                np.save(
                    f"{params.accept_mod_debug_maps_dir}/{obsid_info.scans[l]}_ps_s_misc.npy",
                    np.array([n_k, d_th, dz]),
                )
            sum_obsid[where] += sum_scan[where]
            div_obsid[where] += div_scan[where]
    if np.sum(accepted[:, :, :].flatten()) == 0:
        ps_o_sb_chi2[:] = np.nan
        ps_o_feed_chi2[:] = np.nan
        ps_o_chi2[:] = np.nan
    else:
        map_obsid = np.zeros_like(sum_obsid)
        rms_obsid = np.zeros_like(sum_obsid)
        where = np.where(div_obsid > 0.0)
        map_obsid[where] = sum_obsid[where] / div_obsid[where]
        rms_obsid[where] = np.sqrt(1.0 / div_obsid[where])
        sh = map_obsid.shape
        map_obsid = map_obsid.reshape((sh[0], sh[1], n_sb * n_freqs))
        rms_obsid = rms_obsid.reshape((sh[0], sh[1], n_sb * n_freqs))

        ind_feed = np.array(ind_feed).astype(int)
        ind_feed = np.ma.masked_equal(ind_feed, 0, copy=False).astype(int)
        min_ind = np.min(ind_feed[:, :, :, 0], axis=(0, 1))
        max_ind = np.max(ind_feed[:, :, :, 1], axis=(0, 1))
        ps_o_chi2[:, :, :] = get_ps_chi2(
            map_obsid[min_ind[0] - 1 : max_ind[0], min_ind[1] - 1 : max_ind[1]],
            rms_obsid[min_ind[0] - 1 : max_ind[0], min_ind[1] - 1 : max_ind[1]],
            n_k,
            d_th,
            dz,
            is_feed=True,
            is_slow=is_slow,
            name="o",
        )
        if len(params.accept_mod_debug_maps_dir) > 0:
            np.save(
                f"{params.accept_mod_debug_maps_dir}/{obsid_info.scans[0][:-2]}_ps_o_chi2.npy",
                ps_o_chi2,
            )
            np.save(
                f"{params.accept_mod_debug_maps_dir}/{obsid_info.scans[0][:-2]}_ps_o_map.npy",
                map_obsid[min_ind[0] - 1 : max_ind[0], min_ind[1] - 1 : max_ind[1]],
            )
            np.save(
                f"{params.accept_mod_debug_maps_dir}/{obsid_info.scans[0][:-2]}_ps_o_map_rms.npy",
                rms_obsid[min_ind[0] - 1 : max_ind[0], min_ind[1] - 1 : max_ind[1]],
            )
            np.save(
                f"{params.accept_mod_debug_maps_dir}/{obsid_info.scans[0][:-2]}_ps_o_misc.npy",
                np.array([n_k, d_th, dz]),
            )

        # sum_sb_obsid = np.zeros((n_feeds, len(ra), len(dec), n_sb, 64))
        for i in range(n_feeds):
            min_ind = np.min(ind_feed[:, i, :, 0], axis=0)
            max_ind = np.max(ind_feed[:, i, :, 1], axis=0)

            for j in range(n_sb):
                if np.sum(accepted[:, i, j]) == 0:
                    ps_o_sb_chi2[:, i, j] = np.nan
                else:
                    map_sb = np.zeros((len(ra), len(dec), n_freqs))
                    rms_sb = np.zeros((len(ra), len(dec), n_freqs))
                    where = np.where(div_sb_obsid[i, :, :, j, :] > 0)
                    map_sb[where] = (
                        sum_sb_obsid[i, :, :, j, :][where]
                        / div_sb_obsid[i, :, :, j, :][where]
                    )
                    rms_sb[where] = np.sqrt(1.0 / div_sb_obsid[i, :, :, j, :][where])
                    ps_o_sb_chi2[:, i, j] = get_ps_chi2(
                        map_sb[
                            min_ind[0] - 1 : max_ind[0], min_ind[1] - 1 : max_ind[1]
                        ],
                        rms_sb[
                            min_ind[0] - 1 : max_ind[0], min_ind[1] - 1 : max_ind[1]
                        ],
                        n_k,
                        d_th,
                        dz,
                        is_slow=is_slow,
                        name="o_sb",
                    )
                    if len(params.accept_mod_debug_maps_dir) > 0:
                        np.save(
                            f"{params.accept_mod_debug_maps_dir}/{obsid_info.scans[0][:-2]}_f{i}_sb{j}_ps_o_sb_chi2.npy",
                            ps_o_sb_chi2,
                        )
                        np.save(
                            f"{params.accept_mod_debug_maps_dir}/{obsid_info.scans[0][:-2]}_f{i}_sb{j}_ps_o_sb_map.npy",
                            map_sb[
                                min_ind[0] - 1 : max_ind[0], min_ind[1] - 1 : max_ind[1]
                            ],
                        )
                        np.save(
                            f"{params.accept_mod_debug_maps_dir}/{obsid_info.scans[0][:-2]}_f{i}_sb{j}_ps_o_sb_map_rms.npy",
                            rms_sb[
                                min_ind[0] - 1 : max_ind[0], min_ind[1] - 1 : max_ind[1]
                            ],
                        )
                        np.save(
                            f"{params.accept_mod_debug_maps_dir}/{obsid_info.scans[0][:-2]}_f{i}_sb{j}_ps_o_sb_misc.npy",
                            np.array([n_k, d_th, dz]),
                        )

            if np.sum(accepted[:, i, :].flatten()) == 0:
                ps_o_feed_chi2[:, i, :] = np.nan
            else:
                map_feed = np.zeros(
                    (len(ra), len(dec), n_sb, n_freqs)
                )  # np.zeros((max_ind[0] - min_ind[0] + 2, max_ind[1] - min_ind[1] + 2, n_sb, 64)) #np.zeros((len(ra), len(dec), n_sb, 64))
                rms_feed = np.zeros_like(map_feed)
                where = where = np.where(div_sb_obsid[i, :, :, :, :] > 0)
                map_feed[where] = (
                    sum_sb_obsid[i, :, :, :, :][where]
                    / div_sb_obsid[i, :, :, :, :][where]
                )
                rms_feed[where] = np.sqrt(1.0 / div_sb_obsid[i, :, :, :, :][where])
                map_feed = map_feed[
                    min_ind[0] - 1 : max_ind[0], min_ind[1] - 1 : max_ind[1]
                ]
                rms_feed = rms_feed[
                    min_ind[0] - 1 : max_ind[0], min_ind[1] - 1 : max_ind[1]
                ]
                sh = map_feed.shape
                ps_o_feed_chi2[:, i, :] = get_ps_chi2(
                    map_feed.reshape((sh[0], sh[1], n_sb * n_freqs)),
                    rms_feed.reshape((sh[0], sh[1], n_sb * n_freqs)),
                    n_k,
                    d_th,
                    dz,
                    is_feed=True,
                    is_slow=is_slow,
                    name="o_feed",
                )
                if len(params.accept_mod_debug_maps_dir) > 0:
                    np.save(
                        f"{params.accept_mod_debug_maps_dir}/{obsid_info.scans[0][:-2]}_f{i}_ps_o_feed_chi2.npy",
                        ps_o_feed_chi2,
                    )
                    np.save(
                        f"{params.accept_mod_debug_maps_dir}/{obsid_info.scans[0][:-2]}_f{i}_ps_o_feed_map.npy",
                        map_feed.reshape((sh[0], sh[1], n_sb * n_freqs)),
                    )
                    np.save(
                        f"{params.accept_mod_debug_maps_dir}/{obsid_info.scans[0][:-2]}_f{i}_ps_o_feed_map_rms.npy",
                        rms_feed.reshape((sh[0], sh[1], n_sb * n_freqs)),
                    )
                    np.save(
                        f"{params.accept_mod_debug_maps_dir}/{obsid_info.scans[0][:-2]}_f{i}_ps_o_feed_misc.npy",
                        np.array([n_k, d_th, dz]),
                    )

    return (
        ps_s_sb_chi2,
        ps_s_feed_chi2,
        ps_s_chi2,
        ps_o_sb_chi2,
        ps_o_feed_chi2,
        ps_o_chi2,
        ps_z_s_sb_chi2,
        ps_xy_s_sb_chi2,
    )
    # return (ps_s_sb_chi2, ps_s_feed_chi2, ps_s_chi2, ps_s_stackp_chi2, ps_s_stackfp_chi2, ps_o_sb_chi2,
    #         ps_o_feed_chi2, ps_o_chi2, ps_o_stackp_chi2, ps_o_stackfp_chi2)


def get_ps_chi2(map, rms, n_k, d_th, dz, is_feed=False, is_slow=False, name=""):
    # if is_slow:
    #     with h5py.File("/mn/stornext/d5/data/nilsoles/nils/pipeline/power_spectrum/transfer_functions/tf_slow_scans.h5", "r") as f:
    #         tf = f["/spherically_averaged/transfer_function"][2:]
    #         k_tf = f["/spherically_averaged/k_bin_centers"][2:]
    # else:
    #     with h5py.File("/mn/stornext/d5/data/nilsoles/nils/pipeline/power_spectrum/transfer_functions/tf_fast_scans.h5", "r") as f:
    #         tf = f["/spherically_averaged/transfer_function"][2:]
    #         k_tf = f["/spherically_averaged/k_bin_centers"][2:]

    # tf_interp_log = CubicSpline(np.log10(k_tf), np.log10(tf))
    # def tf_interp(k_tf):
    #     return 10**tf_interp_log(np.log10(k_tf))

    if is_slow:
        speed = "slow"
    else:
        speed = "fast"
    transfer = np.load(f"{current}/TFs/{name}_tf_median_{speed}.npy")

    where = np.where(rms > 0)
    k_bin_edges = np.logspace(-1.8, np.log10(0.5), n_k)
    w = np.zeros_like(rms)
    w[where] = 1 / rms[where] ** 2

    Pk, k, nmodes = compute_power_spec3d(w * map, k_bin_edges, d_th, d_th, dz)
    # print(n_k, Pk.shape, transfer.shape)
    where = np.where((Pk > 0) * np.isfinite(transfer))

    n_sim = 100  # 20
    ps_arr = np.zeros((n_sim, n_k - 1))
    for l in range(n_sim):
        map_n = np.random.randn(*rms.shape) * rms
        ps_arr[l] = compute_power_spec3d(w * map_n, k_bin_edges, d_th, d_th, dz)[0]

    # transfer = 1.0 / np.exp((0.055/k) ** 2.5)  # 6.7e5 / np.exp((0.055/k) ** 2.5)#1.0 / np.exp((0.03/k) ** 2)   ######## Needs to be tested!

    ps_mean = np.mean(ps_arr, axis=0)

    # if is_feed:
    # transfer4 = 1.0 / np.exp((0.050/k) ** 5.5)  + 1e-6
    # transfer = np.array([7.08265320e-07, 1.30980902e-06, 1.87137602e-01, 4.91884922e-01, 6.48433271e-01, 8.27296733e-01, 8.85360854e-01, 8.14043197e-01, 8.03513664e-01]) #1.0 / np.exp((0.050/k) ** 5.5) + 1e-6
    # with open("feed_ps.txt", "ab") as myfile:
    #     np.savetxt(myfile, np.array([Pk, ps_mean]).T)

    ps_std = np.std(ps_arr, axis=0) / transfer
    Pk = Pk / transfer

    n_chi2 = len(Pk[where])
    if n_chi2 < 5:
        return np.nan
    chi = np.sum(((Pk[where] - ps_mean[where]) / ps_std[where]) ** 3)
    chi2 = np.sign(chi) * np.abs(
        (np.sum(((Pk[where] - ps_mean[where]) / ps_std[where]) ** 2) - n_chi2)
        / np.sqrt(2 * n_chi2)
    )

    # if (chi2 > 20.0) and is_feed:
    #     plt.errorbar(k, Pk * transfer, ps_std)
    #     plt.loglog(k, transfer * ps_mean[-1])
    #     plt.loglog(k, ps_mean * transfer)
    #     print(k, ps_std * transfer)
    #     print(chi2)
    #     plt.figure()

    #     plt.imshow(map[3, :, :] * w[3, :, :], interpolation=None)
    #     plt.show()
    return chi2  # , Pk, ps_mean, ps_std, transfer


def get_ps_1d2d_chi2(map, rms, n_k, d_th, dz, is_feed=False):

    where = np.where(rms > 0)
    k_bin_edges = np.logspace(-1.45, np.log10(0.1), n_k)
    w = np.zeros_like(rms)
    w[where] = 1 / rms[where] ** 2

    Pk_1D, Pk, k, nmodes = compute_power_spec1d_2d(w * map, k_bin_edges, d_th, d_th, dz)

    where = np.where(Pk > 0)

    n_sim = 100  # 20
    ps_arr = np.zeros((n_sim, n_k - 1))
    ps_arr_1D = np.zeros((n_sim, len(Pk_1D)))
    for l in range(n_sim):
        map_n = np.random.randn(*rms.shape) * rms
        ps_arr_1D[l], ps_arr[l] = compute_power_spec1d_2d(
            w * map_n, k_bin_edges, d_th, d_th, dz
        )[:2]

    transfer = 1.0  # / np.exp((0.055/k) ** 2.5)  # 6.7e5 / np.exp((0.055/k) ** 2.5)#1.0 / np.exp((0.03/k) ** 2)   ######## Needs to be tested!

    ps_mean = np.mean(ps_arr, axis=0)
    ps_1D_mean = np.mean(ps_arr_1D, axis=0)

    ps_std = np.std(ps_arr, axis=0) / transfer
    Pk = Pk / transfer

    ps_1D_std = np.std(ps_arr_1D, axis=0)

    n_chi2 = len(Pk[where])

    chi = np.sum(((Pk[where] - ps_mean[where]) / ps_std[where]) ** 3)
    chi2 = np.sign(chi) * np.abs(
        (np.sum(((Pk[where] - ps_mean[where]) / ps_std[where]) ** 2) - n_chi2)
        / np.sqrt(2 * n_chi2)
    )

    n_chi2_1D = len(Pk_1D)
    chi_1D = np.sum(((Pk_1D - ps_1D_mean) / ps_1D_std) ** 3)

    chi2_1D = np.sign(chi_1D) * np.abs(
        (np.sum(((Pk_1D - ps_1D_mean) / ps_1D_std) ** 2) - n_chi2_1D)
        / np.sqrt(2 * n_chi2_1D)
    )
    if n_chi2 < 2:
        return chi2_1D, np.nan
    return chi2_1D, chi2


def get_patch_info(path):
    with open(path, "r") as f:
        lines = f.read().splitlines()
        my_list = [[x for x in line.split()] for line in lines]
        my_dict = {y[0]: y[1:7] for y in my_list[:-1]}
    return my_dict


def save_data_2_h5(params, scan_list, scan_data, fieldname, runid):
    filename = data_folder + "scan_data_" + id_string + fieldname + ".h5"
    f1 = h5py.File(filename, "w")
    f1.create_dataset("scan_list", data=scan_list)
    f1.create_dataset("scan_data", data=scan_data)
    dt = h5py.special_dtype(vlen=str)
    stats_list_arr = np.array(stats_list, dtype=dt)
    f1.create_dataset("stats_list", data=stats_list_arr)
    f1.create_dataset("runID", data=runid)
    for key in vars(params):  # Writing entire parameter file to separate hdf5 group.
        if getattr(params, key) == None:  # hdf5 didn't like the None type.
            f1[f"params/{key}"] = "None"
        else:
            f1[f"params/{key}"] = getattr(params, key)
    f1.close()
    return filename


def get_max_runID(folder):
    file_list = os.listdir(folder)
    file_list = [i for i in file_list if "param" in i]
    runid_list = [int(i[:-4].split("_")[-1]) for i in file_list]
    if len(runid_list) == 0:
        maxid = 0
    else:
        maxid = np.max(np.array(runid_list))
    return maxid


if __name__ == "__main__":
    comm = MPI.COMM_WORLD
    Nproc = comm.Get_size()
    rank = comm.Get_rank()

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
    weather_filepath = params.weather_filepath
    observerlog_blacklist_filepath = params.observerlog_blacklist_filepath
    data_folder = params.accept_data_folder
    id_string = params.accept_data_id_string + "_" if params.accept_data_id_string else ""

    copy_folder = data_folder + "parameter_copies/"
    os.makedirs(copy_folder, exist_ok=True)
    runid = get_max_runID(copy_folder) + 1

    for fieldname in fields:
        scan_list, scan_data = get_scan_data(params, fields, fieldname)
        if rank == 0:
            filename = save_data_2_h5(params, scan_list, scan_data, fieldname, runid)
            print(f"Saved scan data to {filename}")

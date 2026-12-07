"""Data selection and data splits from the scan database.

Reads the scan database `scan_data_<accept_data_id_string>_<field>.h5` made by make_scan_data.py,
applies the cuts in `stats_cut` of the `--accept_mod_params` file, makes the split bit-flags
defined in `--jk_def_file`, and writes `jk_data_<accept_data_id_string>_<jk_data_string>_<field>.h5`.

Run serially, e.g.: python -u accept_mod/accept_mod.py -p <param file>
"""
import os
import sys
import math
import importlib.util
import warnings
import h5py
import numpy as np
import matplotlib.pyplot as plt

# Rejected and masked data are NaN, so NaN warnings are expected and not useful.
np.seterr(divide="ignore", invalid="ignore")
warnings.filterwarnings("ignore", message="Mean of empty slice")
warnings.filterwarnings("ignore", message="Degrees of freedom <= 0 for slice")

current = os.path.dirname(os.path.realpath(__file__))
sys.path.append(os.path.dirname(current))
from tools.read_runlist import read_runlist as ext_read_runlist

# Splits into data above and below the median of one statistic, per feed and sideband.
# Key: split name in the split definition file (--jk_def_file). Value: statistic in the database.
# "poly0" and "poly1" are the mean and the slope (across frequency) removed by the polynomial
# filter; sigma, fknee and alpha are the white noise level, knee frequency and slope of a 1/f
# noise fit to their timestreams.
MEDIAN_SPLITS = {
    "half": "mjd",  # time of the scan: first and second half of the observations
    "tsys": "tsys",  # system temperature, averaged over the unmasked frequencies
    "ambt": "airtemp",  # air temperature (C) during the scan
    "dtmp": "dewtemp",  # dew point temperature (C)
    "elev": "el",  # mean telescope elevation
    "wind": "windspeed",  # wind speed (m/s)
    "hmty": "humidity",  # relative humidity (0-1)
    "pres": "pressure",  # air pressure (mbar)
    "wthr": "weather",  # weather forecast value (probability of bad weather)
    "sune": "sun_el",  # elevation of the Sun
    "modi": "moon_dist",  # distance from the pointing to the Moon (deg)
    "sudi": "sun_dist",  # distance from the pointing to the Sun (deg)
    "azmp": "az_amp",  # amplitude of the azimuth template removed by l2gen
    "fpol": "fknee_poly1",  # knee frequency of the poly1 timestream (same split as "fpoI")
    "fpoO": "fknee_poly0",  # knee frequency of the poly0 timestream
    "fpoI": "fknee_poly1",  # knee frequency of the poly1 timestream
    "apoO": "alpha_poly0",  # 1/f slope of the poly0 timestream
    "apoI": "alpha_poly1",  # 1/f slope of the poly1 timestream
    "spoO": "sigma_poly0",  # white noise level of the poly0 timestream
    "spoI": "sigma_poly1",  # white noise level of the poly1 timestream
    "pcaa": "pcsm",  # sum of the amplitudes of the PCA components removed by l2gen
    "s01f": "sigma_mean",  # white noise level of the sideband-mean timestream
    "fk1f": "fknee_mean",  # knee frequency of the sideband-mean timestream
    "al1f": "alpha_mean",  # 1/f slope of the sideband-mean timestream
    "gdi2": "galactic_center_dist_sl2",  # distance from far sidelobe 2 to the galactic centre
    "gdi3": "galactic_center_dist_sl3",  # same for far sidelobe 3
    "gdi4": "galactic_center_dist_sl4",  # same for far sidelobe 4
    "gasl": "galactic_sl_signal",  # Planck 30 GHz signal seen by far sidelobes 2-4 together
    "sdi2": "sun_dist_sl2",  # distance from far sidelobe 2 to the Sun
    "sdi3": "sun_dist_sl3",  # same for far sidelobe 3
    "sdi4": "sun_dist_sl4",  # same for far sidelobe 4
    "mdi2": "moon_dist_sl2",  # distance from far sidelobe 2 to the Moon
    "mdi3": "moon_dist_sl3",  # same for far sidelobe 3
    "mdi4": "moon_dist_sl4",  # same for far sidelobe 4
}

# Sidereal time (deg) where the field changes from rising to setting.
RISE_CUTOFF = {"co2": 87, "co6": 290, "co7": 231}

# Plot range of each statistic in the scan data plots.
PLOT_LIMITS = {
    "obsid": [6000, 40000],
    "scanid": [600000, 4000000],
    "mjd": [58600, 60500],
    "night": [0, 12],
    "sidereal": [0, 360],
    "az": [0, 360],
    "el": [0, 80],
    "chi2": [-6, 6],
    "acceptrate": [0, 1],
    "acceptrate_specific": [0, 1],
    "az_chi2": [-7, 7],
    "max_az_chi2": [-4, 10],
    "med_az_chi2": [-4, 5],
    "fbit": [0, 0],
    "az_amp": [-0.001, 0.001],
    "el_amp": [-1.5, 1.5],
    "n_spikes": [-1, 30],
    "n_jumps": [-0.1, 10.1],
    "n_anomalies": [-0.1, 5.1],
    "n_nan": [-0.1, 10.1],
    "tsys": [0, 120],
    "npca": [-0.1, 12.1],
    "npcaf": [-0.1, 12.1],
    "pca1": [0, 51],
    "pca2": [0, 31],
    "pca3": [0, 21],
    "pca4": [0, 11],
    "pcf1": [0.0, 30.0],
    "pcf2": [0.0, 25.0],
    "pcsm": [0, 60.0],
    "weather": [-0.05, 1.05],
    "kurtosis": [-0.03, 0.03],
    "skewness": [-0.02, 0.02],
    "scan_length": [0, 20],
    "saddlebag": [-0.1, 5.1],
    "acceptmod_error": [-0.1, 5.1],
    "blacklisted": [-0.1, 1.1],
    "sigma_poly0": [0, 0.0025],
    "fknee_poly0": [0, 31],
    "alpha_poly0": [-4, 2],
    "sigma_poly1": [0, 0.0002],
    "fknee_poly1": [0, 10],
    "alpha_poly1": [-4, 2],
    "power_mean": [-1e7, 1.5e8],
    "sigma_mean": [-100, 1100],
    "fknee_mean": [0, 30],
    "alpha_mean": [-4, 2],
    "airtemp": [-25, 45],
    "dewtemp": [-30, 60],
    "humidity": [-0.1, 1.1],
    "pressure": [790, 1010],
    "rain": [-0.1, 3.0],
    "winddir": [-1, 361],
    "windspeed": [-1, 21],
    "moon_dist": [0, 200],
    "moon_angle": [-200, 370],
    "moon_cent_sl": [-0.1, 2.1],
    "moon_outer_sl": [-0.1, 2.1],
    "sun_dist": [0, 181],
    "sun_angle": [-200, 370],
    "sun_cent_sl": [-0.1, 1.1],
    "sun_outer_sl": [-0.1, 2.1],
    "sun_el": [-91, 91],
    "galaxy_sl2_lat": [0, 90],
    "galaxy_sl3_lat": [0, 90],
    "galaxy_sl4_lat": [0, 90],
    "galactic_center_dist_sl2": [0, 180],
    "galactic_center_dist_sl3": [0, 180],
    "galactic_center_dist_sl4": [0, 180],
    "galactic_sl_signal": [-1, 50],
    "sun_dist_sl2": [0, 180],
    "sun_dist_sl3": [0, 180],
    "sun_dist_sl4": [0, 180],
    "moon_dist_sl2": [0, 180],
    "moon_dist_sl3": [0, 180],
    "moon_dist_sl4": [0, 180],
    "ps_chi2": [-20, 30],
    "ps_s_sb_chi2": [-20, 30],
    "ps_s_feed_chi2": [-20, 100],
    "ps_s_chi2": [-20, 200],
    "ps_o_sb_chi2": [-20.0, 30.0],
    "ps_o_feed_chi2": [-20.0, 80.0],
    "ps_o_chi2": [-20.0, 160.0],
    "ps_z_s_sb_chi2": [-60.0, 40.0],
    "ps_xy_s_sb_chi2": [-60.0, 40.0],
}


def make_accept_list(stats: dict, stats_cut: dict):
    """Apply the cuts in stats_cut to each statistic.

    Returns:
        accept_list: (n_scans, n_feeds, n_sidebands), True where the data pass all cuts.
        reject_reason: (n_scans, n_feeds, n_sidebands, n_stats), True for each cut that rejects.
        acceptrates: (n_stats + 1), fraction of the data left before and after each cut.
    """
    acceptrate = stats["acceptrate"]
    accept_list = np.ones(acceptrate.shape, dtype=bool)
    reject_reason = np.zeros((*acceptrate.shape, len(stats)), dtype=bool)

    # Normalized by the number of real feeds (19) times sidebands (4).
    n_total = acceptrate.shape[0] * 19 * 4
    acceptrates = np.zeros(len(stats) + 1)
    acceptrates[0] = np.nansum(acceptrate[accept_list]) / n_total
    for i, (name, values) in enumerate(stats.items()):
        lower, upper = stats_cut[name]
        # A NaN limit means no cut on that side (comparisons with NaN are False).
        # NaN data are rejected if at least one limit is set.
        rejected = (values < lower) | (values > upper)
        if not (np.isnan(lower) and np.isnan(upper)):
            rejected |= np.isnan(values)
        reject_reason[..., i] = rejected
        accept_list &= ~rejected
        acceptrates[i + 1] = np.nansum(acceptrate[accept_list]) / n_total
        print(acceptrates[i + 1], name, stats_cut[name])
    return accept_list, reject_reason, acceptrates


def read_jk_param(filepath: str):
    """Read the split names from a split definition file (`--jk_def_file`).

    The first line gives the number of splits, including the accept list on the second line.
    Lines containing "$" are temporal splits, which are not made here.
    """
    with open(filepath) as my_file:
        raw_lines = [line.split()[:3] for line in my_file]
    lines = [line for line in raw_lines if "$" not in line]
    n_temporal_splits = len(raw_lines) - len(lines)
    n_split = int(lines[0][0]) - n_temporal_splits
    split_names = [line[0] for line in lines[2 : n_split + 1]]
    return split_names, n_split


def make_jk_list(params, stats: dict, scan_list: np.ndarray, fieldname: str, accept_list: np.ndarray, jk_def_file: str):
    """Make the split bit-flags for all splits in jk_def_file.

    Returns:
        jk_list: (n_scans, n_feeds, n_sidebands). 0 for rejected data. For accepted data bit 0 is
            set, and bit n tells which half of split n the data belong to.
        cutoff_list: (n_splits, n_feeds, n_sidebands), value where each split divides the data.
        split_names: names of the splits, in bit order.
    """
    split_names, n_split = read_jk_param(jk_def_file)
    cutoff_list = np.zeros((n_split - 1, 20, 4), dtype="f")
    jk_list = np.zeros(accept_list.shape, dtype=np.int64)
    if not np.any(accept_list):
        return jk_list, cutoff_list, split_names

    # Fixed seed for the tiny random numbers some splits add to break ties between equal values.
    np.random.seed(0)

    # All splits except "elev" are made separately in each quarter of the data, so that they are
    # balanced in elevation and in rising/setting field:
    # low/high elevation (median per feed and sideband) x rising/setting field (sidereal time).
    el = stats["el"].copy()
    el[~accept_list] = np.nan
    low_el = el < np.nanpercentile(el, 50.0, axis=0)
    if fieldname not in RISE_CUTOFF:
        raise ValueError(f"No rising/setting sidereal time cutoff defined for field {fieldname}.")
    sid = stats["sidereal"].copy()
    if fieldname == "co6":
        sid[sid < 50] += 360  # the co6 track crosses sidereal time 0
    rising = sid < RISE_CUTOFF[fieldname]

    for n, split_name in enumerate(split_names, start=1):
        print(n, split_name)
        if split_name == "elev":
            implement_split(params, split_name, n, stats, scan_list, fieldname, accept_list, jk_list, cutoff_list)
            continue
        for el_half in [low_el, ~low_el]:
            for rise_half in [rising, ~rising]:
                quarter = accept_list & el_half & rise_half
                implement_split(params, split_name, n, stats, scan_list, fieldname, quarter, jk_list, cutoff_list)

    jk_list[~accept_list] = 0
    jk_list[accept_list] += 1
    return jk_list, cutoff_list, split_names


def set_bit(jk_list: np.ndarray, where: np.ndarray, bit: int):
    """Set `bit` in jk_list where `where` is True; the bit must not be set already."""
    assert np.all(jk_list[where] & bit == 0)
    jk_list[where] |= bit


def implement_split(params, split_name: str, n: int, stats: dict, scan_list: np.ndarray, fieldname: str,
                    accept_list: np.ndarray, jk_list: np.ndarray, cutoff_list: np.ndarray):
    """Set bit n of jk_list for the accepted data in one half of split `split_name`.

    jk_list and cutoff_list are changed in place. Only data where accept_list is True are used.
    """
    check_bit = 1 << n
    shape = accept_list.shape

    # Splits at the median per feed and sideband, of one statistic or a quantity made from it.
    values = None
    if split_name in MEDIAN_SPLITS:
        values = stats[MEDIAN_SPLITS[split_name]].copy()
    elif split_name in ["gab2", "gab3", "gab4"]:  # far sidelobe 2-4 galactic latitude
        values = np.abs(stats[f"galaxy_sl{split_name[-1]}_lat"])
    elif split_name == "widr":  # north-south wind direction
        values = np.cos(np.radians(stats["winddir"]))
    elif split_name == "wint":  # days from mid-winter (15 Jan 2020 = MJD 58863)
        days_since_mid_winter = (stats["mjd"] - 58863) % 365
        values = np.minimum(np.abs(days_since_mid_winter), np.abs(365 - days_since_mid_winter))
    elif split_name == "rain":
        values = stats["rain"].copy()
        values += np.random.normal(0, 1e-6, shape)
    elif split_name == "npca":  # number of PCA components removed, all and per feed
        values = stats["npca"] + stats["npcaf"]
        values += np.random.normal(0, 1e-4, shape[0])[:, None, None]
    elif split_name == "obhf":  # first and second half of the scans in each obsid
        values = np.zeros(shape) + (scan_list % 100)[:, None, None]
        values += np.random.normal(0, 1e-6, shape)
    if values is not None:
        values[~accept_list] = np.nan
        cutoff = np.nanpercentile(values, 50.0, axis=0)
        set_bit(jk_list, values > cutoff, check_bit)
        cutoff_list[n - 1] = cutoff
        return

    # Splits at one median over all feeds and sidebands.
    if split_name in ["dayn", "sidr", "sid1", "sid2", "sid3"]:
        if split_name == "dayn":  # hours from 2 AM local time
            values = stats["night"].copy()
            values += np.random.normal(0, 1e-6, shape)
        elif split_name == "sidr":
            values = stats["sidereal"]
        else:  # distance in sidereal time from 160, 200 or 240 deg
            values = np.abs(stats["sidereal"] - {"sid1": 160, "sid2": 200, "sid3": 240}[split_name])
        cutoff = np.nanpercentile(values[accept_list], 50.0)
        set_bit(jk_list, accept_list & (values > cutoff), check_bit)
        cutoff_list[n - 1] = cutoff

    # Splits by a fixed rule.
    elif split_name == "odde":  # odd and even obsids
        odd = (scan_list // 100) % 2 == 1
        set_bit(jk_list, accept_list & odd[:, None, None], check_bit)
    elif "rnd" in split_name.casefold() or "trtp" in split_name.casefold():
        # Random half of the accepted scans, separately for each feed and sideband.
        if "rnd" in split_name.casefold():
            # Every possible rnd split name (e.g. "rndA", "RNDb") gets its own sub-seed: the sum of
            # its character codes, increased until it is unique. So different names give
            # different random splits for the same jk_rnd_split_seed.
            subseeds = {}
            for prefix in ["rnd", "RND", "Rnd", "RNd", "rNd", "RnD", "rnD", "rND"]:
                for letter in list(range(65, 91)) + list(range(97, 123)):  # A-Z and a-z
                    name = prefix + chr(letter)
                    subseed = sum(ord(c) for c in name)
                    while subseed in subseeds.values():
                        subseed += 1
                    subseeds[name] = subseed
            np.random.seed(params.jk_rnd_split_seed + subseeds[split_name])
        else:
            np.random.seed(42)
        bits = np.zeros(shape, dtype=bool)
        for ifeed in range(shape[1]):
            for isb in range(shape[2]):
                indices = np.flatnonzero(accept_list[:, ifeed, isb])
                np.random.shuffle(indices)
                bits[indices[: len(indices) // 2], ifeed, isb] = True
        set_bit(jk_list, bits, check_bit)
    elif split_name == "sdlb":  # saddlebags 3 and 4 versus 1 and 2
        set_bit(jk_list, accept_list & (stats["saddlebag"] > 2.5), check_bit)
    elif split_name == "cesc":  # constant-elevation scans
        set_bit(jk_list, accept_list & (stats["fbit"] == 32), check_bit)
    elif split_name == "snup":  # Sun above -5 deg elevation
        set_bit(jk_list, accept_list & (stats["sun_el"] > -5.0), check_bit)
    elif split_name == "rise":  # rising field
        sid = stats["sidereal"].copy()
        if fieldname == "co6":
            sid[sid > 180] -= 360
        cutoff = {"co2": 87, "co6": -75, "co7": 231}[fieldname]
        set_bit(jk_list, accept_list & (sid < cutoff), check_bit)
        cutoff_list[n - 1] = cutoff
    else:
        raise ValueError(f"Unknown split type: {split_name}")


if __name__ == "__main__":
    from l2gen_argparser import parser
    params = parser.parse_args()
    if not params.runlist:
        raise ValueError("A runlist must be specified in parameter file or terminal.")

    spec = importlib.util.spec_from_file_location(params.accept_mod_params[:-3], os.path.join(current, params.accept_mod_params))
    accept_params = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(accept_params)
    stats_cut = accept_params.stats_cut

    # Field names, in the order they first appear in the runlist.
    fields = []
    for scan in ext_read_runlist(params, ignore_existing=False):
        if scan[4] not in fields:
            fields.append(scan[4])

    if params.jk_rnd_split_seed is not None:
        params.jk_data_string = params.jk_data_string + f"_rnd{params.jk_rnd_split_seed}"

    data_folder = params.accept_data_folder
    id_string = params.accept_data_id_string + "_" if params.accept_data_id_string else ""
    jk_string = params.jk_data_string + "_" if params.jk_data_string else ""

    for fieldname in fields:
        scan_data_filename = data_folder + "scan_data_" + id_string + fieldname + ".h5"
        with h5py.File(scan_data_filename, mode="r") as my_file:
            scan_list = my_file["scan_list"][()]
            scan_data = my_file["scan_data"][()]
            stats_list = list(my_file["stats_list"][()].astype(str))
        if stats_list != list(stats_cut.keys()):
            print(f"WARNING: The stats in {scan_data_filename} differ from the stats_cut keys in {params.accept_mod_params}. Using the stats list of the scan database.")

        # Only keep scans inside the obsid range of the parameter file (scanid = obsid * 100 + n).
        scans_in_range = (scan_list >= params.obsid_start * 100) * (scan_list < (params.obsid_stop + 1) * 100)
        scan_list = scan_list[scans_in_range]
        scan_data = scan_data[scans_in_range]
        # Each statistic by name, shape (n_scans, n_feeds, n_sidebands).
        stats = {name: scan_data[..., i] for i, name in enumerate(stats_list)}

        accept_list, reject_reason, acceptrates = make_accept_list(stats, stats_cut)
        print("Made accept list")
        jk_list, cutoff_list, split_list = make_jk_list(params, stats, scan_list, fieldname, accept_list, params.jk_def_file)
        print("Made jk_list")

        jk_data_filename = data_folder + "jk_data_" + id_string + jk_string + fieldname + ".h5"
        with h5py.File(jk_data_filename, "w") as my_file:
            my_file["scan_list"] = scan_list
            my_file["acceptrates"] = acceptrates
            my_file["accept_list"] = accept_list
            my_file["reject_reason"] = reject_reason
            my_file["jk_list"] = jk_list
            my_file["cutoff_list"] = cutoff_list
            my_file["stats_list"] = np.array(stats_list, dtype=h5py.special_dtype(vlen=str))
            my_file["split_list"] = np.array(split_list, dtype=h5py.special_dtype(vlen=str))
            for key, value in vars(params).items():  # hdf5 cannot store None
                my_file[f"params/{key}"] = "None" if value is None else value
        print(f"Saved jk data to {jk_data_filename}")

        if params.make_accept_mod_plots:
            print("Making scan data plots")
            plot_folder = os.path.join(data_folder, "plots", fieldname)
            os.makedirs(plot_folder, exist_ok=True)
            plot_name = os.path.join(plot_folder, f"{params.accept_data_id_string}_{fieldname}_{params.map_name}")

            plot_stats = [name for name in stats_list if name in PLOT_LIMITS]
            n_rows = math.ceil(len(plot_stats) / 4)
            fig_hist, ax_hist = plt.subplots(n_rows, 4, figsize=(36, len(plot_stats) * 3 / 4))
            fig_time, ax_time = plt.subplots(n_rows, 4, figsize=(36, len(plot_stats) * 3 / 4))
            mjd = stats["mjd"].flatten()
            week_edges = np.arange(np.floor(mjd.min()), np.ceil(mjd.max()) + 1, 7)
            for i, name in enumerate(plot_stats):
                lower, upper = PLOT_LIMITS[name]
                # Values outside the plot range are shown at its edges.
                clipped = np.clip(stats[name], lower + 1e-8, upper - 1e-8)

                # Histogram of each feed (thin) and of all feeds (thick), with the cut limits.
                ax = ax_hist[i // 4, i % 4]
                for ifeed in range(clipped.shape[1]):
                    ax.hist(clipped[:, ifeed].flatten(), density=True, bins=100, range=(lower, upper), histtype="step", lw=1.0, alpha=0.3, color="k")
                ax.hist(clipped.flatten(), density=True, bins=100, range=(lower, upper), histtype="step", lw=2)
                ax.axvline(stats_cut[name][0], ls="--", c="k")
                ax.axvline(stats_cut[name][1], ls="--", c="k")
                ax.set_title(name)

                # Values against time, with the weekly mean. Weeks with less data than
                # 5 scans per day (x 20 feeds x 4 sidebands) get no mean.
                values = stats[name].flatten()
                good = ~np.isnan(values)
                weekly_sum = np.histogram(mjd[good], week_edges, weights=values[good])[0]
                weekly_mean = weekly_sum / np.histogram(mjd[good], week_edges)[0]
                weekly_mean[np.histogram(mjd, week_edges)[0] < 7 * 5 * 20 * 4] = np.nan
                ax = ax_time[i // 4, i % 4]
                ax.axhline(stats_cut[name][0], ls="--", c="k")
                ax.axhline(stats_cut[name][1], ls="--", c="k")
                ax.scatter(mjd[::31], clipped.flatten()[::31], s=0.01, alpha=0.1)
                ax.plot(week_edges[:-1], np.clip(weekly_mean, lower + 1e-8, upper - 1e-8), c="tab:orange")
                ax.set_title(name)

            for fig, suffix in [(fig_hist, "_histograms.png"), (fig_time, "_time_plot.png")]:
                fig.tight_layout()
                fig.savefig(plot_name + suffix, bbox_inches="tight", dpi=200)
                plt.close(fig)

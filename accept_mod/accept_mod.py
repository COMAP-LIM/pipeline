"""Data selection and data splits from the scan database.

Reads the scan database `scan_data_<accept_data_id_string>_<field>.h5` made by make_scan_data.py,
applies the cuts in `stats_cut` of the `--accept_mod_params` file, makes the split bit-flags
defined in `--jk_def_file`, and writes `jk_data_<accept_data_id_string>_<jk_data_string>_<field>.h5`.

Run serially, e.g.: python -u accept_mod/accept_mod.py -p <param file>
"""
import h5py
import numpy as np
import matplotlib.pyplot as plt
import os
import sys
import math
import importlib
import warnings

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
warnings.filterwarnings("ignore", message="Degrees of freedom <= 0 for slice.")


def extract_data_from_array(data, stats_string):
    try:
        index = stats_list.index(stats_string)
        outdata = data[:, :, :, index]
        return outdata
    except ValueError:
        print('Did not find statistic "' + stats_string + '" in stats list.')
        return 0


def make_accept_list(params, accept_params, scan_data):
    n_scans, n_det, n_sb, _ = scan_data.shape
    accept_list = np.ones((n_scans, n_det, n_sb), dtype=bool)
    reject_reason = np.zeros((n_scans, n_det, n_sb, 100), dtype=bool)

    temp_bool = np.zeros((n_scans, n_det, n_sb), dtype=bool)

    # decline all sidebands that are entirely masked
    acceptrate = extract_data_from_array(scan_data, "acceptrate")

    # accept_list[:, 7, :] = False

    acc = np.zeros(len(stats_list) + 1)
    acc[0] = np.nansum(acceptrate[accept_list]) / (n_scans * 19 * 4)
    for i, stat_string in enumerate(stats_list):
        stats = extract_data_from_array(scan_data, stat_string)
        cuts = accept_params.stats_cut[stat_string]
        temp_bool[:, :, :] = False
        if not np.isnan(cuts[0]):
            accept_list[np.where(stats < cuts[0])] = False
            accept_list[np.where(np.isnan(stats))] = False
            temp_bool[np.where(stats < cuts[0])] = True
            temp_bool[np.where(np.isnan(stats))] = True
            reject_reason[:, :, :, i] = temp_bool
            # reject_reason[:, :, :, i][np.argwhere(stats < cuts[0])] = True
            # reject_reason[:, :, :, i][np.argwhere(np.isnan(stats))] = True
        if not np.isnan(cuts[1]):
            accept_list[np.where(stats > cuts[1])] = False
            accept_list[np.where(np.isnan(stats))] = False
            temp_bool[np.where(stats > cuts[1])] = True
            temp_bool[np.where(np.isnan(stats))] = True
            reject_reason[:, :, :, i] = temp_bool
            # reject_reason[:, :, :, i][np.argwhere(stats < cuts[1])] = True
            # reject_reason[:, :, :, i][np.argwhere(np.isnan(stats))] = True

        acc[i + 1] = np.nansum(acceptrate[accept_list]) / (n_scans * 19 * 4)
        print(acc[i + 1], stat_string, cuts)

    return accept_list, reject_reason, acc


def read_jk_param(filepath):
    with open(filepath) as my_file:
        raw_lines = [line.split()[:3] for line in my_file]
        lines = [line for line in raw_lines if "$" not in line]
        n_temporal_splits = len(raw_lines) - len(lines)
        n_split = int(lines[0][0]) - n_temporal_splits
        lines = lines[2 : n_split + 1]
        strings = [l[0] for l in lines]
        types = [int(l[1]) for l in lines]

    return strings, types, n_split


def make_jk_list(params, accept_list, scan_list, scan_data, jk_param):
    strings, types, n_split = read_jk_param(jk_param)

    cutoff_list = np.zeros((n_split - 1, 20, 4), dtype="f")

    n_scans, n_det, n_sb, _ = scan_data.shape
    jk_list = np.zeros((n_scans, n_det, n_sb), dtype=np.int64)

    if not np.any(accept_list.flatten()):
        jk_list[:] = 0
        return jk_list, cutoff_list, strings

    el = extract_data_from_array(scan_data, "el").copy()
    el[~accept_list] = np.nan
    cutoff = np.nanpercentile(el, 50.0, axis=0)
    el0_mask = el < cutoff

    if True:
        jk_list_test = jk_list.copy()
        sid = extract_data_from_array(scan_data, "sidereal").copy()
        sid[~accept_list] = np.nan
        if fieldname == "co2":
            cutoff = 87
        elif fieldname == "co6":
            wh = np.where(sid < 50)
            sid[wh] += 360
            cutoff = 290
        elif fieldname == "co7":
            cutoff = 231

        rise0_mask = sid < cutoff

        el0_rise0_mask = el0_mask & rise0_mask
        el0_rise1_mask = el0_mask & (~rise0_mask)
        el1_rise0_mask = (~el0_mask) & rise0_mask
        el1_rise1_mask = (~el0_mask) & (~rise0_mask)
        accept_list00 = accept_list.copy()
        accept_list01 = accept_list.copy()
        accept_list10 = accept_list.copy()
        accept_list11 = accept_list.copy()
        accept_list00[~el0_rise0_mask] = False
        accept_list01[~el0_rise1_mask] = False
        accept_list10[~el1_rise0_mask] = False
        accept_list11[~el1_rise1_mask] = False
        for j, string in enumerate(strings):
            print(j + 1, string)
            if (
                string == "elev"
            ):  # Hacky solution to have the split be evenly distributed across the elevation PSX split.
                implement_split(
                    params, accept_list, scan_data, jk_list, cutoff_list, string, j + 1
                )
            else:
                implement_split(
                    params,
                    accept_list00,
                    scan_data,
                    jk_list,
                    cutoff_list,
                    string,
                    j + 1,
                )
                implement_split(
                    params,
                    accept_list01,
                    scan_data,
                    jk_list,
                    cutoff_list,
                    string,
                    j + 1,
                )
                implement_split(
                    params,
                    accept_list10,
                    scan_data,
                    jk_list,
                    cutoff_list,
                    string,
                    j + 1,
                )
                implement_split(
                    params,
                    accept_list11,
                    scan_data,
                    jk_list,
                    cutoff_list,
                    string,
                    j + 1,
                )

    else:
        # The old method, only ensuring that splits were even in elev.
        jk_list0 = np.zeros((n_scans, n_det, n_sb), dtype=np.int64)
        jk_list1 = np.zeros((n_scans, n_det, n_sb), dtype=np.int64)
        scan_data0 = scan_data.copy()
        scan_data1 = scan_data.copy()
        scan_data0[~el0_mask] = np.nan
        scan_data1[el0_mask] = np.nan
        accept_list0 = accept_list.copy()
        accept_list1 = accept_list.copy()
        accept_list0[~el0_mask] = False
        accept_list1[el0_mask] = False
        for j, string in enumerate(strings):
            if (
                string == "elev"
            ):  # Hacky solution to have the split be evenly distributed across the elevation PSX split.
                implement_split(
                    params, accept_list, scan_data, jk_list, cutoff_list, string, j + 1
                )
            else:
                implement_split(
                    params,
                    accept_list0,
                    scan_data0,
                    jk_list0,
                    cutoff_list,
                    string,
                    j + 1,
                )
                implement_split(
                    params,
                    accept_list1,
                    scan_data1,
                    jk_list1,
                    cutoff_list,
                    string,
                    j + 1,
                )
        jk_list += jk_list0 + jk_list1

    # insert 0 on rejected sidebands, add 1 on accepted
    jk_list[np.invert(accept_list)] = 0
    jk_list[accept_list] += 1

    assert np.max(jk_list) <= np.sum(2 ** np.arange(len(strings) + 1))

    return jk_list, cutoff_list, strings


def set_bit(jk_list, where, bit):
    assert np.all(jk_list[where] & bit == 0)
    jk_list[where] |= bit


def implement_split(params, accept_list, scan_data, jk_list, cutoff_list, string, n):

    check_bit = 1 << n
    # Generating all possible random split keys
    import itertools

    rndstrings = [
        "rnd",
        "RND",
        "Rnd",
        "RNd",
        "rNd",
        "RnD",
        "rnD",
        "rND",
    ]

    capital_letter_range = list(range(65, 91))
    letter_range = list(range(97, 123))
    total_range = capital_letter_range + letter_range
    combos = list(itertools.product(rndstrings, total_range))
    subseeds = []
    allstrings = []
    for combo in combos:
        combostring, i = combo
        combostring = combostring + chr(i)
        allstrings.append(combostring)
        subseed = np.sum([ord(c) for c in combostring])
        while subseed in subseeds:
            subseed += 1
        subseeds.append(subseed)

    # even/odd
    if string == "odde":
        obsid = [int(str(scanid)[:-2]) for scanid in scan_list]
        odd = np.array(obsid) % 2
        odd = np.zeros((scan_data.shape[:-1]), dtype=int) + odd[:, None, None]
        odd[~accept_list] = 0
        set_bit(jk_list, odd == 1, check_bit)
        cutoff_list[n - 1] = 0.0  # placeholder (no real cutoff value)
    elif "rnd" in string.casefold():
        # random scan split
        seed = params.jk_rnd_split_seed
        seed += subseeds[allstrings.index(string)]
        np.random.seed(seed)

        bits = np.zeros((scan_data.shape[:-1]), dtype=np.int64)
        for ifeed in range(scan_data.shape[1]):
            for isb in range(scan_data.shape[2]):
                indices = np.arange(scan_data.shape[0], dtype=np.int64)
                indices = indices[accept_list[:, ifeed, isb]]
                np.random.shuffle(indices)
                bits[indices[: indices.shape[0] // 2], ifeed, isb] = 1

        set_bit(jk_list, np.where(bits == 1), check_bit)
        cutoff_list[n - 1] = 0.0  # placeholder (no real cutoff value)
    elif "trtp" in string.casefold():
        # random scan split
        seed = 42
        np.random.seed(seed)
        bits = np.zeros((scan_data.shape[:-1]), dtype=np.int64)
        for ifeed in range(scan_data.shape[1]):
            for isb in range(scan_data.shape[2]):
                indices = np.arange(scan_data.shape[0], dtype=np.int64)
                indices = indices[accept_list[:, ifeed, isb]]
                np.random.shuffle(indices)
                bits[indices[: indices.shape[0] // 2], ifeed, isb] = 1
        set_bit(jk_list, bits == 1, check_bit)

        cutoff_list[n - 1] = 0.0  # placeholder (no real cutoff value)
    elif string == "dayn":
        # day/night split
        closetonight = extract_data_from_array(scan_data, "night").copy()
        closetonight[~accept_list] = np.nan
        closetonight += np.random.normal(0, 1e-6, closetonight.shape)
        cutoff = np.nanpercentile(closetonight, 50.0)
        set_bit(jk_list, np.where(closetonight > cutoff), check_bit)
        cutoff_list[n - 1] = cutoff
    elif string == "half":
        # halfmission split
        mjd = extract_data_from_array(scan_data, "mjd").copy()
        mjd[~accept_list] = np.nan
        cutoff = np.nanpercentile(mjd, 50.0, axis=0)
        set_bit(jk_list, np.where(mjd > cutoff), check_bit)
        cutoff_list[n - 1] = cutoff
    elif string == "tsys":
        # halfmission split
        tsys = extract_data_from_array(scan_data, "tsys").copy()
        tsys[~accept_list] = np.nan
        cutoff = np.nanpercentile(tsys, 50, axis=0)
        set_bit(jk_list, np.where(tsys > cutoff), check_bit)
        cutoff_list[n - 1] = cutoff
    elif string == "sdlb":
        # saddlebag split
        saddlebags = extract_data_from_array(scan_data, "saddlebag")
        set_bit(jk_list, np.where(saddlebags > 2.5), check_bit)

        cutoff_list[n - 1] = 0.0  # placeholder
    elif string == "sidr":
        # sidereal time split
        sid = extract_data_from_array(scan_data, "sidereal")
        cutoff = np.nanpercentile(sid[accept_list], 50.0)
        # print('Sidereal time cutoff: ', cutoff)
        set_bit(jk_list, np.where(sid > cutoff), check_bit)

        cutoff_list[n - 1] = cutoff
    elif string == "sid1":
        # sidereal time split
        sid = extract_data_from_array(scan_data, "sidereal")
        sid = np.abs(sid - 160)
        cutoff = np.nanpercentile(sid[accept_list], 50.0)
        # print('Sidereal time cutoff: ', cutoff)
        set_bit(jk_list, np.where(sid > cutoff), check_bit)
        cutoff_list[n - 1] = cutoff
    elif string == "sid2":
        # sidereal time split
        sid = extract_data_from_array(scan_data, "sidereal")
        sid = np.abs(sid - 200)
        cutoff = np.nanpercentile(sid[accept_list], 50.0)
        # print('Sidereal time cutoff: ', cutoff)
        set_bit(jk_list, np.where(sid > cutoff), check_bit)
        cutoff_list[n - 1] = cutoff
    elif string == "sid3":
        # sidereal time split
        sid = extract_data_from_array(scan_data, "sidereal").copy()
        sid[~accept_list] = np.nan
        sid = np.abs(sid - 240)
        cutoff = np.nanpercentile(sid[accept_list], 50.0, axis=0)
        # print('Sidereal time cutoff: ', cutoff)
        set_bit(jk_list, np.where(sid > cutoff), check_bit)
        cutoff_list[n - 1] = cutoff
    elif string == "cesc":
        fbit = extract_data_from_array(scan_data, "fbit")
        set_bit(jk_list, np.where(fbit == 32), check_bit)
        cutoff_list[n - 1] = 0.0  # placeholder'
    elif string == "ambt":
        # ambient temperature split
        ambt = extract_data_from_array(scan_data, "airtemp").copy()
        ambt[~accept_list] = np.nan
        cutoff = np.nanpercentile(ambt, 50.0, axis=0)
        set_bit(jk_list, np.where(ambt > cutoff), check_bit)
        cutoff_list[n - 1] = cutoff
    elif string == "dtmp":
        # dew temperature
        #  temperature split
        dtmp = extract_data_from_array(scan_data, "dewtemp").copy()
        dtmp[~accept_list] = np.nan
        cutoff = np.nanpercentile(dtmp, 50.0, axis=0)
        set_bit(jk_list, np.where(dtmp > cutoff), check_bit)
        cutoff_list[n - 1] = cutoff
    elif string == "elev":
        # elevation split
        el = extract_data_from_array(scan_data, "el").copy()
        el[~accept_list] = np.nan
        cutoff = np.nanpercentile(el, 50.0, axis=0)
        set_bit(jk_list, np.where(el > cutoff), check_bit)
        cutoff_list[n - 1] = cutoff
    elif string == "wind":
        # windspeed split
        wind = extract_data_from_array(scan_data, "windspeed").copy()
        wind[~accept_list] = np.nan
        cutoff = np.nanpercentile(wind, 50.0, axis=0)
        set_bit(jk_list, np.where(wind > cutoff), check_bit)
        cutoff_list[n - 1] = cutoff

    elif string == "widr":
        # north-south wind direction split
        winddir = extract_data_from_array(scan_data, "winddir").copy()
        winddir[~accept_list] = np.nan
        cutoff = np.nanpercentile(np.cos(np.radians(winddir)), 50.0, axis=0)
        set_bit(jk_list, np.where(winddir > cutoff), check_bit)
        cutoff_list[n - 1] = cutoff

    elif string == "hmty":
        # humidity split
        humidity = extract_data_from_array(scan_data, "humidity").copy()
        humidity[~accept_list] = np.nan
        cutoff = np.nanpercentile(humidity, 50.0, axis=0)
        set_bit(jk_list, np.where(humidity > cutoff), check_bit)
        cutoff_list[n - 1] = cutoff

    elif string == "pres":
        # pressure split
        pressure = extract_data_from_array(scan_data, "pressure").copy()
        pressure[~accept_list] = np.nan
        cutoff = np.nanpercentile(pressure, 50.0, axis=0)
        set_bit(jk_list, np.where(pressure > cutoff), check_bit)
        cutoff_list[n - 1] = cutoff

    elif string == "rain":
        # rain split
        rain = extract_data_from_array(scan_data, "rain").copy()
        rain[~accept_list] = np.nan
        rain += np.random.normal(0, 1e-6, rain.shape)
        cutoff = np.nanpercentile(rain, 50.0, axis=0)
        set_bit(jk_list, np.where(rain > cutoff), check_bit)
        cutoff_list[n - 1] = cutoff

    elif string == "wthr":
        # weather split
        weather = extract_data_from_array(scan_data, "weather").copy()
        weather[~accept_list] = np.nan
        cutoff = np.nanpercentile(weather, 50.0, axis=0)
        set_bit(jk_list, np.where(weather > cutoff), check_bit)
        cutoff_list[n - 1] = cutoff

    elif string == "sune":
        # sun_elevation split
        sunel = extract_data_from_array(scan_data, "sun_el").copy()
        sunel[~accept_list] = np.nan
        cutoff = np.nanpercentile(sunel, 50.0, axis=0)
        set_bit(jk_list, np.where(sunel > cutoff), check_bit)
        cutoff_list[n - 1] = cutoff

    elif string == "snup":
        # sun_up split (sun elevation > -5 deg)
        sunel = extract_data_from_array(scan_data, "sun_el").copy()
        set_bit(jk_list, np.where(sunel > -5.0), check_bit)
        cutoff_list[n - 1] = 0.0  # placeholder

    elif string == "modi":
        # distance to moon split
        moondist = extract_data_from_array(scan_data, "moon_dist").copy()
        moondist[~accept_list] = np.nan
        cutoff = np.nanpercentile(moondist, 50.0, axis=0)
        set_bit(jk_list, np.where(moondist > cutoff), check_bit)
        cutoff_list[n - 1] = cutoff

    elif string == "sudi":
        # distance to sun split
        sundist = extract_data_from_array(scan_data, "sun_dist").copy()
        sundist[~accept_list] = np.nan
        cutoff = np.nanpercentile(sundist, 50.0, axis=0)
        set_bit(jk_list, np.where(sundist > cutoff), check_bit)
        cutoff_list[n - 1] = cutoff

    elif string == "wint":
        mjd = extract_data_from_array(scan_data, "mjd").copy()
        mjd[~accept_list] = np.nan
        mid_winter = 58863  # 15. Jan 2020
        days_since_mid_winter = (mjd - mid_winter) % 365
        close_to_winter = np.minimum(
            np.abs(days_since_mid_winter), np.abs(365 - days_since_mid_winter)
        )
        cutoff = np.nanpercentile(close_to_winter, 50.0, axis=0)
        set_bit(jk_list, np.where(close_to_winter > cutoff), check_bit)
        cutoff_list[n - 1] = cutoff

    elif string == "rise":
        sid = extract_data_from_array(scan_data, "sidereal")
        if fieldname == "co2":
            cutoff = 87
        elif fieldname == "co6":
            wh = np.where(sid > 180)
            sid[wh] -= 360
            cutoff = -75
        elif fieldname == "co7":
            cutoff = 231
        else:
            print("Unknown field: ", fieldname, " rising split invalid")
            cutoff = 0
        set_bit(jk_list, np.where(sid < cutoff), check_bit)
        cutoff_list[n - 1] = cutoff

    elif string == "azmp":  ## az filter amplitude
        az_amp = extract_data_from_array(scan_data, "az_amp").copy()
        az_amp[~accept_list] = np.nan
        cutoff = np.nanpercentile(az_amp, 50.0, axis=0)
        set_bit(jk_list, np.where(az_amp > cutoff), check_bit)
        cutoff_list[n - 1] = cutoff

    elif string == "fpol":  ## fknee of second polyfilter component
        fknee = extract_data_from_array(scan_data, "fknee_poly1").copy()
        fknee[~accept_list] = np.nan
        cutoff = np.nanpercentile(fknee, 50.0, axis=0)
        set_bit(jk_list, np.where(fknee > cutoff), check_bit)
        cutoff_list[n - 1] = cutoff

    elif string == "fpoO":  ## fknee of first polyfilter component
        fknee = extract_data_from_array(scan_data, "fknee_poly0").copy()
        fknee[~accept_list] = np.nan
        cutoff = np.nanpercentile(fknee, 50.0, axis=0)
        set_bit(jk_list, np.where(fknee > cutoff), check_bit)

        cutoff_list[n - 1] = cutoff

    elif string == "fpoI":  ## fknee of second polyfilter component
        fknee = extract_data_from_array(scan_data, "fknee_poly1").copy()
        fknee[~accept_list] = np.nan
        cutoff = np.nanpercentile(fknee, 50, axis=0)
        set_bit(jk_list, np.where(fknee > cutoff), check_bit)
        cutoff_list[n - 1] = cutoff

    elif string == "apoO":  ## alpha of second polyfilter component
        alpha = extract_data_from_array(scan_data, "alpha_poly0").copy()
        alpha[~accept_list] = np.nan
        cutoff = np.nanpercentile(alpha, 50.0, axis=0)
        set_bit(jk_list, np.where(alpha > cutoff), check_bit)
        cutoff_list[n - 1] = cutoff

    elif string == "apoI":  ## alpha of first polyfilter component
        alpha = extract_data_from_array(scan_data, "alpha_poly1").copy()
        alpha[~accept_list] = np.nan
        cutoff = np.nanpercentile(alpha, 50.0, axis=0)
        set_bit(jk_list, np.where(alpha > cutoff), check_bit)
        cutoff_list[n - 1] = cutoff

    elif string == "spoO":  ## sigma of second polyfilter component
        sigma = extract_data_from_array(scan_data, "sigma_poly0").copy()
        sigma[~accept_list] = np.nan
        cutoff = np.nanpercentile(sigma, 50.0, axis=0)
        set_bit(jk_list, np.where(sigma > cutoff), check_bit)
        cutoff_list[n - 1] = cutoff

    elif string == "spoI":  ## sigma of first polyfilter component
        sigma = extract_data_from_array(scan_data, "sigma_poly1").copy()
        sigma[~accept_list] = np.nan
        cutoff = np.nanpercentile(sigma, 50.0, axis=0)
        set_bit(jk_list, np.where(sigma > cutoff), check_bit)
        cutoff_list[n - 1] = cutoff

    elif string == "npca":
        npca = extract_data_from_array(scan_data, "npca").copy()
        npcaf = extract_data_from_array(scan_data, "npcaf").copy()
        npca_both = npca + npcaf
        npca_both[~accept_list] = np.nan
        npca_both += np.random.normal(0, 1e-4, npca_both.shape[0])[:, None, None]
        cutoff = np.nanpercentile(npca_both, 50.0, axis=0)
        set_bit(jk_list, np.where(npca_both > cutoff), check_bit)

        cutoff_list[n - 1] = cutoff

    elif string == "pcaa":
        pca_ampl_sum = extract_data_from_array(scan_data, "pcsm").copy()
        pca_ampl_sum[~accept_list] = np.nan
        cutoff = np.nanpercentile(pca_ampl_sum, 50.0, axis=0)
        set_bit(jk_list, np.where(pca_ampl_sum > cutoff), check_bit)

        cutoff_list[n - 1] = cutoff

    elif string == "s01f":
        sigma0_1f = extract_data_from_array(scan_data, "sigma_mean").copy()
        sigma0_1f[~accept_list] = np.nan
        cutoff = np.nanpercentile(sigma0_1f, 50.0, axis=0)
        set_bit(jk_list, np.where(sigma0_1f > cutoff), check_bit)
        cutoff_list[n - 1] = cutoff

    elif string == "fk1f":
        fknee_1f = extract_data_from_array(scan_data, "fknee_mean").copy()
        fknee_1f[~accept_list] = np.nan
        cutoff = np.nanpercentile(fknee_1f, 50.0, axis=0)
        set_bit(jk_list, np.where(fknee_1f > cutoff), check_bit)
        cutoff_list[n - 1] = cutoff

    elif string == "al1f":
        alpha_1f = extract_data_from_array(scan_data, "alpha_mean").copy()
        alpha_1f[~accept_list] = np.nan
        cutoff = np.nanpercentile(alpha_1f, 50.0, axis=0)
        set_bit(jk_list, np.where(alpha_1f > cutoff), check_bit)
        cutoff_list[n - 1] = cutoff

    elif string == "obhf":
        # obsid = [int(str(scanid)[:-2]) for scanid in scan_list]
        scanid = np.array([int(str(scanid)[-2:]) for scanid in scan_list])
        scanid_recast = np.zeros(scan_data.shape[:-1]) + scanid[:, None, None]
        scanid_recast[~accept_list] = np.nan
        scanid_recast += np.random.normal(0, 1e-6, scanid_recast.shape)
        cutoff = np.nanpercentile(scanid_recast, 50.0, axis=0)
        set_bit(jk_list, np.where(scanid_recast > cutoff), check_bit)
        cutoff_list[n - 1] = cutoff

        ######## Here you can add new jack-knives  ############
        ### elif .......:
        ###


    elif string == "gab2":
        # Sidelobe 2 high vs low galactic lat
        glat = np.abs(extract_data_from_array(scan_data, "galaxy_sl2_lat"))
        glat[~accept_list] = np.nan
        cutoff = np.nanpercentile(glat, 50.0, axis=0)
        set_bit(jk_list, np.where(glat > cutoff), check_bit)
        cutoff_list[n - 1] = cutoff

    elif string == "gab3":
        # Sidelobe 3 high vs low galactic lat
        glat = np.abs(extract_data_from_array(scan_data, "galaxy_sl3_lat"))
        glat[~accept_list] = np.nan
        cutoff = np.nanpercentile(glat, 50.0, axis=0)
        set_bit(jk_list, np.where(glat > cutoff), check_bit)
        cutoff_list[n - 1] = cutoff

    elif string == "gab4":
        # Sidelobe 4 high vs low galactic lat
        glat = np.abs(extract_data_from_array(scan_data, "galaxy_sl4_lat"))
        glat[~accept_list] = np.nan
        cutoff = np.nanpercentile(glat, 50.0, axis=0)
        set_bit(jk_list, np.where(glat > cutoff), check_bit)
        cutoff_list[n - 1] = cutoff


    elif string == "gdi2":
        # Sidelobe 2 high vs low galactic lat
        gdist = extract_data_from_array(scan_data, "galactic_center_dist_sl2").copy()
        gdist[~accept_list] = np.nan
        cutoff = np.nanpercentile(gdist, 50.0, axis=0)
        set_bit(jk_list, np.where(gdist > cutoff), check_bit)
        cutoff_list[n - 1] = cutoff

    elif string == "gdi3":
        # Sidelobe 3 high vs low galactic lat
        gdist = extract_data_from_array(scan_data, "galactic_center_dist_sl3").copy()
        gdist[~accept_list] = np.nan
        cutoff = np.nanpercentile(gdist, 50.0, axis=0)
        set_bit(jk_list, np.where(gdist > cutoff), check_bit)
        cutoff_list[n - 1] = cutoff

    elif string == "gdi4":
        # Sidelobe 4 high vs low galactic lat
        gdist = extract_data_from_array(scan_data, "galactic_center_dist_sl4").copy()
        gdist[~accept_list] = np.nan
        cutoff = np.nanpercentile(gdist, 50.0, axis=0)
        set_bit(jk_list, np.where(gdist > cutoff), check_bit)
        cutoff_list[n - 1] = cutoff

    elif string == "gasl":
        # Approximate total sidelobe pickup from Planck LFI 30 GHz map
        galactic_sl_signal = extract_data_from_array(scan_data, "galactic_sl_signal").copy()
        galactic_sl_signal[~accept_list] = np.nan
        cutoff = np.nanpercentile(galactic_sl_signal, 50.0, axis=0)
        set_bit(jk_list, np.where(galactic_sl_signal > cutoff), check_bit)
        cutoff_list[n - 1] = cutoff

    elif string == "sdi2":
        # Sidelobe 2 to sun distance
        sun_distance = extract_data_from_array(scan_data, "sun_dist_sl2").copy()
        sun_distance[~accept_list] = np.nan
        cutoff = np.nanpercentile(sun_distance, 50.0, axis=0)
        set_bit(jk_list, np.where(sun_distance > cutoff), check_bit)
        cutoff_list[n - 1] = cutoff

    elif string == "sdi3":
        # Sidelobe 3 to sun distance
        sun_distance = extract_data_from_array(scan_data, "sun_dist_sl3").copy()
        sun_distance[~accept_list] = np.nan
        cutoff = np.nanpercentile(sun_distance, 50.0, axis=0)
        set_bit(jk_list, np.where(sun_distance > cutoff), check_bit)
        cutoff_list[n - 1] = cutoff

    elif string == "sdi4":
        # Sidelobe 4 to sun distance
        sun_distance = extract_data_from_array(scan_data, "sun_dist_sl4").copy()
        sun_distance[~accept_list] = np.nan
        cutoff = np.nanpercentile(sun_distance, 50.0, axis=0)
        set_bit(jk_list, np.where(sun_distance > cutoff), check_bit)
        cutoff_list[n - 1] = cutoff

    elif string == "mdi2":
        # Sidelobe 2 to moon distance
        moon_distance = extract_data_from_array(scan_data, "moon_dist_sl2").copy()
        moon_distance[~accept_list] = np.nan
        cutoff = np.nanpercentile(moon_distance, 50.0, axis=0)
        set_bit(jk_list, np.where(moon_distance > cutoff), check_bit)
        cutoff_list[n - 1] = cutoff

    elif string == "mdi3":
        # Sidelobe 3 to moon distance
        moon_distance = extract_data_from_array(scan_data, "moon_dist_sl3").copy()
        moon_distance[~accept_list] = np.nan
        cutoff = np.nanpercentile(moon_distance, 50.0, axis=0)
        set_bit(jk_list, np.where(moon_distance > cutoff), check_bit)
        cutoff_list[n - 1] = cutoff

    elif string == "mdi4":
        # Sidelobe 4 to moon distance
        moon_distance = extract_data_from_array(scan_data, "moon_dist_sl4").copy()
        moon_distance[~accept_list] = np.nan
        cutoff = np.nanpercentile(moon_distance, 50.0, axis=0)
        set_bit(jk_list, np.where(moon_distance > cutoff), check_bit)
        cutoff_list[n - 1] = cutoff

    else:
        print('Unknown split type: ', string)
    return jk_list


def save_jk_2_h5(params, scan_list, acceptrates, accept_list, reject_reason, jk_list, cutoff_list, split_list, fieldname, runID): 
    filename = data_folder + 'jk_data_' + id_string + jk_string + fieldname + '.h5'
    f1 = h5py.File(filename, 'w')
    f1.create_dataset('scan_list', data=scan_list)
    f1.create_dataset('acceptrates', data=acceptrates)
    f1.create_dataset('accept_list', data=accept_list)
    f1.create_dataset('reject_reason', data=reject_reason)
    f1.create_dataset('jk_list', data=jk_list)
    f1.create_dataset('cutoff_list', data=cutoff_list)
    dt = h5py.special_dtype(vlen=str)
    stats_list_arr = np.array(stats_list, dtype=dt)
    f1.create_dataset('stats_list', data=stats_list_arr)
    split_list_arr = np.array(split_list, dtype=dt)
    f1.create_dataset('split_list', data=split_list_arr)
    f1.create_dataset("runID", data = runID)
    for key in vars(params):  # Writing entire parameter file to separate hdf5 group.
        if getattr(params, key) == None:  # hdf5 didn't like the None type.
            f1[f"params/{key}"] = "None"
        else:
            f1[f"params/{key}"] = getattr(params, key)
    f1.close()
    return filename

if __name__ == "__main__":
    from l2gen_argparser import parser
    params = parser.parse_args()
    if not params.runlist:
        raise ValueError("A runlist must be specified in parameter file or terminal.")

    spec = importlib.util.spec_from_file_location(params.accept_mod_params[:-3], os.path.join(current, params.accept_mod_params))
    accept_params = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(accept_params)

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
            runid = my_file["runID"][()]
        if stats_list != list(accept_params.stats_cut.keys()):
            print(f"WARNING: The stats in {scan_data_filename} differ from the stats_cut keys in {params.accept_mod_params}. Using the stats list of the scan database.")

        # Only keep scans inside the obsid range of the parameter file (scanid = obsid * 100 + n).
        scans_in_range = (scan_list >= params.obsid_start * 100) * (scan_list < (params.obsid_stop + 1) * 100)
        scan_list = scan_list[scans_in_range]
        scan_data = scan_data[scans_in_range]

        accept_list, reject_reason, acc = make_accept_list(params, accept_params, scan_data)
        print("Made accept list")
        jk_list, cutoff_list, split_list = make_jk_list(params, accept_list, scan_list, scan_data, params.jk_def_file)
        print("Made jk_list")
        jk_data_name = save_jk_2_h5(params, scan_list, acc, accept_list, reject_reason, jk_list, cutoff_list, split_list, fieldname, runid)
        print(f"Saved jk data to {jk_data_name}")

        if params.make_accept_mod_plots:
            ### Making scan data plots ###
            print("Making scan data plots")
            plot_folder = os.path.join(data_folder, "plots", fieldname)
            if not os.path.exists(plot_folder):
                os.makedirs(plot_folder, exist_ok=True)

            lims = {
                "obsid" : [6000, 40000],
                "scanid" : [600000, 4000000],
                "mjd" : [58600, 60500],
                "night": [0, 12],
                "sidereal" : [0, 360],
                "az" : [0, 360],
                "el" : [0, 80],
                "chi2" : [-6, 6],
                "acceptrate" : [0, 1],
                "acceptrate_specific" : [0, 1],
                "az_chi2" : [-7, 7],
                "max_az_chi2" : [-4, 10],
                "med_az_chi2" : [-4, 5],
                "fbit" : [0, 0],
                "az_amp" : [-0.001, 0.001],
                "el_amp" : [-1.5, 1.5],
                "n_spikes" : [-1, 30],
                "n_jumps" : [-0.1, 10.1],
                "n_anomalies" : [-0.1, 5.1],
                "n_nan" : [-0.1, 10.1],
                "tsys" : [0, 120],
                "npca" : [-0.1, 12.1],
                "npcaf" : [-0.1, 12.1],
                "pca1" : [0, 51],
                "pca2" : [0, 31],
                "pca3" : [0, 21],
                "pca4" : [0, 11],
                'pcf1' : [0.0, 30.0],
                'pcf2' : [0.0, 25.0],
                'pcsm' : [0, 60.0],
                "weather" : [-0.05, 1.05],
                "kurtosis" : [-0.03, 0.03],
                "skewness" : [-0.02, 0.02],
                "scan_length" : [0, 20],
                "saddlebag" : [-0.1, 5.1],
                "acceptmod_error" : [-0.1, 5.1],
                "blacklisted" : [-0.1, 1.1],
                "sigma_poly0" : [0, 0.0025],
                "fknee_poly0" : [0, 31],
                "alpha_poly0" : [-4, 2],
                "sigma_poly1" : [0, 0.0002],
                "fknee_poly1" : [0, 10],
                "alpha_poly1" : [-4, 2],
                "power_mean" : [-1e7, 1.5e8],
                "sigma_mean" : [-100, 1100],
                "fknee_mean" : [0, 30],
                "alpha_mean" : [-4, 2],
                "airtemp" : [-25, 45],
                "dewtemp" : [-30, 60],
                "humidity" : [-0.1, 1.1],
                "pressure" : [790, 1010],
                "rain" : [-0.1, 3.0],
                "winddir" : [-1, 361],
                "windspeed" : [-1, 21],
                "moon_dist" : [0, 200],
                "moon_angle" : [-200, 370],
                "moon_cent_sl" : [-0.1, 2.1],
                "moon_outer_sl" : [-0.1, 2.1],    
                "sun_dist" : [0, 181],
                "sun_angle" : [-200, 370],
                "sun_cent_sl" : [-0.1, 1.1],
                "sun_outer_sl" : [-0.1, 2.1],
                "sun_el" : [-91, 91],
                "galaxy_sl2_lat": [0, 90],  # 2nd sidelobe pointing in galactic lat
                "galaxy_sl3_lat": [0, 90],  # 3rd sidelobe pointing in galactic lat
                "galaxy_sl4_lat": [0, 90],  # 4th sidelobe pointing in galactic lat
                "galactic_center_dist_sl2": [0, 180],  # 2nd sidelobe distance to galactic center
                "galactic_center_dist_sl3": [0, 180],  # 3rd sidelobe distance to galactic center
                "galactic_center_dist_sl4": [0, 180],  # 4th sidelobe distance to galactic center
                "galactic_sl_signal": [-1, 50], # approximate galactic sidelobe signal 
                "sun_dist_sl2": [0, 180],  # 2nd sidelobe distance to sun 
                "sun_dist_sl3": [0, 180],  # 3rd sidelobe distance to sun
                "sun_dist_sl4": [0, 180],  # 4th sidelobe distance to sun
                "moon_dist_sl2": [0, 180],  # 2nd sidelobe distance to moon
                "moon_dist_sl3": [0, 180],  # 3rd sidelobe distance to moon
                "moon_dist_sl4": [0, 180],  # 4th sidelobe distance to moon
                "ps_chi2" : [-20, 30],
                "ps_s_sb_chi2" : [-20, 30],
                "ps_s_feed_chi2" : [-20, 100],
                "ps_s_chi2" : [-20, 200],
                "ps_o_sb_chi2": [-20.0, 30.0],
                "ps_o_feed_chi2": [-20.0, 80.0],
                "ps_o_chi2": [-20.0, 160.0],
                "ps_z_s_sb_chi2": [-60.0, 40.0],
                "ps_xy_s_sb_chi2": [-60.0, 40.0]}

            stats_cut = accept_params.stats_cut

            Nstats = len(stats_list) - 14
            
            
            def downsample(mjd, data, bin_size_days=1):
                mjd_start = int(np.floor(mjd.min()))
                mjd_stop = int(np.ceil(mjd.max()))
                bins = np.arange(mjd_start, mjd_stop+1, bin_size_days)
                Nbins = bins.shape[0]
                data_binned = np.zeros((Nbins)) + np.nan
                N_binned = np.zeros((Nbins))
                for ibin in range(Nbins-1):
                    data_binned[ibin] = np.nanmean(data[(mjd >= bins[ibin])*(mjd < bins[ibin+1])])
                    N_binned[ibin] = np.sum((mjd >= bins[ibin])*(mjd < bins[ibin+1]))
                data_binned[N_binned < bin_size_days*5*20*4] = np.nan
                return bins, data_binned
            
            fig, ax = plt.subplots(int(math.ceil(Nstats/4)), 4, figsize=(12*3, Nstats*3/4))
            for i in range(Nstats):
                stat = stats_list[i]
                stat_cut = stats_cut[stat]
                histrange = lims[stat]
                _data = scan_data[:,:,:,i].copy()
                _data[_data < histrange[0]] = histrange[0] + 1e-8
                _data[_data > histrange[1]] = histrange[1] - 1e-8
                for ifeed in range(_data.shape[1]):
                    ax[i//4, i%4].hist(_data[:,ifeed].flatten(), density=True, bins=100, range=histrange, histtype="step", lw=1.0, alpha=0.3, color="k")
                ax[i//4, i%4].hist(_data.flatten(), density=True, bins=100, range=histrange, histtype="step", lw=2)
                ax[i//4, i%4].axvline(stat_cut[0], ls="--", c="k")
                ax[i//4, i%4].axvline(stat_cut[1], ls="--", c="k")
                ax[i//4, i%4].set_title(stat)

                    
            plt.tight_layout()
            plt.savefig(os.path.join(plot_folder, params.accept_data_id_string + "_" + fieldname + f"_{params.map_name}" + "_histograms.png"), bbox_inches="tight", dpi=200)

            fig, ax = plt.subplots(int(math.ceil(Nstats/4)), 4, figsize=(12*3, Nstats*3/4))
            for i in range(Nstats):
                stat = stats_list[i]
                stat_cut = stats_cut[stat]
                histrange = lims[stat]
                _data = scan_data[:,:,:,i].flatten().copy()
                _data[_data < histrange[0]] = histrange[0] + 1e-8
                _data[_data > histrange[1]] = histrange[1] - 1e-8

                bins_weeks, data_weeks = downsample(scan_data[:,:,:,2].flatten(), scan_data[:,:,:,i].flatten(), bin_size_days=7)
                data_weeks[data_weeks < histrange[0]] = histrange[0] + 1e-8
                data_weeks[data_weeks > histrange[1]] = histrange[1] - 1e-8

                ax[i//4, i%4].axhline(stat_cut[0], ls="--", c="k")
                ax[i//4, i%4].axhline(stat_cut[1], ls="--", c="k")
                ax[i//4, i%4].scatter(scan_data[:,:,:,2].flatten()[::31], _data[::31], s=0.01, alpha=0.1)
                ax[i//4, i%4].plot(bins_weeks, data_weeks, c="tab:orange")
                ax[i//4, i%4].set_title(stat)
            plt.tight_layout()
            plt.savefig(os.path.join(plot_folder, params.accept_data_id_string + "_" + fieldname + f"_{params.map_name}" + "_time_plot.png"), bbox_inches="tight", dpi=200)

# 1. Usage

## 1.1 Installation
There are two things that need to happen before a raw git clone of this repo will run:
1. Compile all of the C files in the `C_libs` folder, and
2. Create an empty directory called `logs` in the main `pipeline` repo (this one is just a bug)
   ```
   bash C_libs/setup.sh
   mkdir logs
   ```

## 1.2 Command-line usage and argparse
l2gen.py uses argparse for arguments (run `python3 l2gen.py --help` for all options, or have a look in the l2gen_argparse.py file).
Example usage:
```
python l2gen.py --obsid_start 10000 --runlist my_runlist.txt --write_inter_files True
```

However, it's easier to add these parameters to a *parameter file*, using the following syntax:
```
python l2gen.py --params param_file.txt
```
Example of a file containing the same three parameters as above (sadly no comments allowed):
```
--obsid_start 10000
--runlist my_runlist.txt
--write_inter_files True
```


## 1.3 MPI
l2gen.py support MPI, in the excepted way:
```
mpirun -n 16 python l2gen.py --param param_file.txt
```
The memory requirement is about 2-3 times the size of a scan, per process.

To run on multiple nodes, use machinefiles, in the usual way:
```
mpirun --machinefile machinefile.txt python l2gen.py --param param_file.txt
```
machinefile.txt looking like:
```
owl18:16
owl19:16
owl20:16
```


## 1.4 Scan database, data selection and data splits (accept_mod)
After l2gen, two scripts in the `accept_mod` folder decide which data go into the maps:

1. **make_scan_data.py** builds the *scan database*. It reads every level2 file in the runlist and computes a set of statistics (pointing, weather, Sun/Moon/galaxy distances, noise properties, PCA amplitudes, power spectrum chi2, …) for each scan, feed and sideband. This step is slow and runs with MPI.
2. **accept_mod.py** reads the scan database, applies the cuts, and makes the split bit-flags used by the mapmaker. This step takes about a minute and runs on a single process (no MPI).

Run them in this order, with the same parameter file:
```
mpirun -n 64 python -u -m mpi4py accept_mod/make_scan_data.py -p param_file.txt
python -u accept_mod/accept_mod.py -p param_file.txt
```
Because the steps are separate, you only need to build the database once. To try other cuts or other splits, change the parameter file and rerun `accept_mod.py` alone.

### Parameters
| Parameter | Used by | Meaning |
|---|---|---|
| `--runlist`, `--fields`, `--obsid_start`, `--obsid_stop` | both | Which scans to include. `obsid_stop` is inclusive. |
| `--level2_dir` | make_scan_data | Where the level2 files are read from. |
| `--accept_data_folder` | both | Folder for the database and the split files. |
| `--accept_data_id_string` | both | Name tag of the database file. Both scripts must use the same value. |
| `--accept_mod_params` | both | The cut file, e.g. `accept_params_va5_galaxy_no_weather.py`. A file name is looked up in the `accept_mod` folder; an absolute path also works. |
| `--jk_def_file` | accept_mod | Definition of the splits. Examples are in `/mn/stornext/d16/cmbco/comap/data/aux_data/jk_lists/`. |
| `--jk_data_string` | accept_mod | Name tag of the split file. |
| `--jk_rnd_split_seed` | accept_mod | Seed for random splits. If set, `_rnd<seed>` is added to the split file name. |
| `--make_accept_mod_plots` | accept_mod | If True, save histograms and time plots of each statistic, with the cut limits drawn in. |

### The cut file
The cut file defines a dictionary `stats_cut`. Each key is a statistic, and each value is a `[lower, upper]` limit:
```
stats_cut = {
    'el': [35.0, 65.0],                         # keep 35 <= elevation <= 65 deg
    'tsys': [25.0, 65.0],
    'moon_dist': [10, 180],
    'galactic_sl_signal': [float("nan"), float("nan")],  # no cut
    ...
}
```
- `accept_mod.py` rejects a scan/feed/sideband if the statistic is below `lower` or above `upper`. It is also rejected if the statistic is NaN, when that limit is set.
- `nan` for a limit means "no cut on this side".
- The keys also decide **which statistics the database contains**. `make_scan_data.py` computes one column per key, in the order of the keys.

So when you run `accept_mod.py` with a different cut file than the one used to build the database, the new file must have an entry for every statistic in the database. Otherwise `accept_mod.py` stops with a `KeyError`. If the two lists differ, `accept_mod.py` prints a warning and uses the list stored in the database.

To add a new statistic, add it to the cut file, compute it in `get_scan_stats` in `make_scan_data.py`, and rebuild the database.

### Output files
All files are written to `accept_data_folder`, one per field.

`scan_data_<accept_data_id_string>_<field>.h5` (from make_scan_data.py):
| Dataset | Shape | Content |
|---|---|---|
| `scan_list` | (n_scans) | Scan IDs |
| `scan_data` | (n_scans, 20 feeds, 4 sidebands, n_stats) | The statistics |
| `stats_list` | (n_stats) | Name of each statistic (last axis of `scan_data`) |
| `runID` | scalar | Run number |
| `params/` | | All parameters of the run |

`jk_data_<accept_data_id_string>_<jk_data_string>_<field>.h5` (from accept_mod.py), read by tod2comap:
| Dataset | Shape | Content |
|---|---|---|
| `scan_list` | (n_scans) | Scan IDs |
| `accept_list` | (n_scans, 20, 4) | True if the scan/feed/sideband passes all cuts |
| `reject_reason` | (n_scans, 20, 4, 100) | True for each statistic that rejected the data (index = position in `stats_list`) |
| `acceptrates` | (n_stats + 1) | Fraction of data left after each cut is applied, in order |
| `jk_list` | (n_scans, 20, 4) | Split bit-flags. 0 means rejected. For accepted data bit 0 is set, and bit n tells which half of the n-th split the data belong to |
| `split_list` | (n_splits) | Names of the splits, in bit order (bit 1 = first name) |
| `cutoff_list` | (n_splits, 20, 4) | Value of the statistic where each split divides the data, per feed and sideband |
| `stats_list`, `runID`, `params/` | | As in the scan database |

With `--make_accept_mod_plots True`, plots are saved in `accept_data_folder/plots/<field>/`.


# 2. Code and Development
## 2.1 Code overview
* **l2gen.py** - The main code. Contains the class `l2gen_runner`, which reads the parameters and runlist, spawns MPI processes, and creates a series of instances of the `l2gen` class, each processing a single scan.
* **l2gen_argparse.py** - File containing all argparsing. Imported by the `l2gen_runner` class.
* **l2gen_l2class** - Contains the `level2_file` class, which is the data object holding all level2 data. It also reads level1 files from disk, and writes level2 files to disk.
* **l2gen_filters.py** - The file where all the filters used by the `l2gen` class are stored. These filters take a `level2_file` class object as input, and modifies it in different ways.
* **accept_mod/make_scan_data.py** - Builds the scan database from the level2 files (MPI). The statistics are computed in `get_scan_stats` and, for the power spectrum tests, in `get_power_spectra`. See section 1.4.
* **accept_mod/accept_mod.py** - Applies the cuts (`make_accept_list`) and makes the split bit-flags (`make_jk_list`, `implement_split`) from the scan database. See section 1.4.
* **accept_mod/accept_params_\*.py** - Cut files. They also decide which statistics the scan database contains.


## 2.2 Creating a new filter
...

## 2.3 Generating a simulation cube
```
import l2_simulations as sims
from l2gen_argparser import parser

# read in default parameters
params = parser.parse_args()
# probably want to change:
params.sim_npix_x = 120 # number of pixels in the output map, in the angular x direction (RA)
params.sim_npix_y = 120 # number of pixels in the output map, in the angular y direction (Dec)
params.sim_nmaps = 1024 # number of frequency channels in the output map
params.sim_output_dir = './simulations' # directory in which to save the output simulation files

# set up generator object
simgen = sims.SimGenerator(params)

# run
simgen.run()
```


# 3. TODO
- [ ] **Signal injection simulation filter**: Filter which reads a simulation cube, and insertes it into the TOD.
- [ ] **PCA optimizations**: Currently using SKLearn PCA filter, which isn't parallelized. Want a Ctypes module which calculates and removes a single PCA component.
- [ ] **Adaptive number of PCA modes**: Instead of a static number of PCA modes, calculate and remove modes until some criteria is reached (eigenvalue threshold, probably).
- [ ] **Finish frequency filter**: The implemented frequency filter does not seem to be working optimally, and some debuging is required.

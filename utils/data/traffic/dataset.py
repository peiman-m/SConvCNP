import hashlib
import pickle
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Literal

import einops
import numpy as np
import pandas as pd
from tqdm import tqdm


def ensure_dir(path: str | Path) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


def get_data_path(*parts: str) -> Path:
    """Get the absolute path to a data file."""
    base_path = (
        Path(__file__).resolve().parents[3] / "dataset-files" / "traffic"
    )  # TODO: This is hardcoded. Be careful!
    return base_path.joinpath(*parts)


class TrafficDataset:
    """
    Traffic Dataset class that handles downloading, processing, and loading Traffic data.

    This class is responsible for all data management operations including:
    - Downloading the data files from KaggleHub if they don't exist
    - Loading data from multiple years
    - Interpolating missing values
    - Windowing the time series data
    - Computing statistics and normalizing data
    - Creating train/val/test splits
    - Caching processed data for faster loading

    The datasets available are:
    - ca: California traffic data
    """

    # Available datasets and years
    AVAILABLE_AREAS = {"ca"}
    AVAILABLE_YEARS = {2017, 2018, 2019, 2020, 2021}

    # Dataset splits
    SPLIT_RATIOS = {"train": 0.6, "validation": 0.1, "test": 0.3}

    # Default window settings
    DEFAULT_WINDOW = dict(size=14, unit="day")

    # Cache directory
    CACHE_DIR = get_data_path() / "cache"

    # Threshold for dropping columns with too many nans
    MISSING_THRESH = 0.5

    def __init__(
        self,
        area: str = "ca",
        years: list[int] | None = None,
        subset: Literal["train", "validation", "test"] = "train",
        normalize: Literal["none", "minmax", "zscore"] = "none",
        window_size: int = DEFAULT_WINDOW["size"],
        time_unit: Literal["minute", "hour", "day"] = DEFAULT_WINDOW["unit"],
        download: bool = True,
        random_state: int = 42,
        use_cached: bool = True,
        subsample_factor: int = 6,
    ) -> None:
        """Initialize the Traffic dataset.

        Args:
            area: Which area to use ("ca").
            years: List of years to include, e.g., [2018, 2019]. If None, uses all available years.
            subset: Which subset of data to use ("train", "validation", or "test").
            normalize: Normalization method to apply:
                     "none": No normalization
                     "minmax": Min-max normalization (scales to [0,1])
                     "zscore": Z-score normalization (zero mean, unit variance)
            window_size: Size of the window in the specified unit.
            time_unit: Unit for the window size ("minute", "hour", or "day").
            download: Whether to download the data if not available.
            random_state: Random seed for train/val/test split.
            use_cached: Whether to use cached data if available.
            subsample_factor: Factor by which to subsample the time series. If N, keeps every Nth row.
                            Note: The original data has 5-minute sampling frequency, so
                            subsample_factor=3 means 3*5=15 minute intervals.
                            Default is 6 (30-minute intervals).
        """
        # Validate inputs
        if area not in self.AVAILABLE_AREAS:
            raise ValueError(
                f'Unknown area "{area}" for Traffic data. '
                f"Must be one of {self.AVAILABLE_AREAS}."
            )

        if subset not in ["train", "validation", "test"]:
            raise ValueError(
                f'Unknown subset "{subset}" for Traffic data. '
                'Must be one of "train", "validation", or "test".'
            )

        if normalize not in ["none", "minmax", "zscore"]:
            raise ValueError(
                f'Unknown normalization method "{normalize}" for Traffic data. '
                'Must be one of "none", "minmax", or "zscore".'
            )

        if time_unit not in ["minute", "hour", "day"]:
            raise ValueError(
                f'Unknown time unit "{time_unit}" for Traffic data. '
                'Must be one of "minute", "hour", or "day".'
            )

        if subsample_factor < 1:
            raise ValueError(
                f'subsample_factor must be >= 1, got {subsample_factor}'
            )

        self.years = years or sorted(self.AVAILABLE_YEARS)
        for yr in self.years:
            if yr not in self.AVAILABLE_YEARS:
                raise ValueError(
                    f'Unknown year "{yr}" for Traffic data. '
                    f"Must be one of {self.AVAILABLE_YEARS}."
                )

        # Set instance variables
        self.area = area
        self.years = years or self.AVAILABLE_YEARS
        self.subset = subset
        self.normalize = normalize
        self.window_size = window_size
        self.time_unit = time_unit
        self.download = download
        self.random_state = random_state
        self.use_cached = use_cached
        self.subsample_factor = subsample_factor

        # Create cache directory if it doesn't exist
        ensure_dir(self.CACHE_DIR)
        self.cache_key = self._make_cache_key()
        self.cache_data_path = self.CACHE_DIR / f"{self.cache_key}_data.pkl"
        self.cache_stats_path = self.CACHE_DIR / f"{self.cache_key}_stats.pkl"

        if use_cached and self._load_cache():
            print(
                f"[INFO] Loaded traffic dataset from cache: {self.cache_data_path}"
            )
            return

        self._ensure_data_available()
        self._load_impute()
        self._split()
        self._compute_stats()  # always use train split
        if self.normalize != "none":
            self._normalize()
        if use_cached:
            self._save_cache()
        self._create_windows()

    def _ensure_data_available(self) -> None:
        """Check for raw files in data path; if missing and download is enabled, pull them."""
        path = get_data_path()
        ensure_dir(path)
        missing = [
            yr
            for yr in self.years
            if not (path / f"{self.area}_his_raw_{yr}.h5").exists()
        ]
        if missing:
            if not self.download:
                raise FileNotFoundError(f"Missing {missing} and download=False.")
            print(f"[INFO] Downloading missing traffic files: {missing}")
            self._download(path)

    def _load_impute(self) -> None:
        """Concatenate per‐year HDF5 tables, drop columns >50% missing,
        and fill remaining missing values in‐place."""
        # Load each year's raw data (without imputing yet)
        frames = []
        for year in self.years:
            df_year = pd.read_hdf(get_data_path(f"{self.area}_his_raw_{year}.h5"))
            frames.append(df_year)

        # Concatenate along the time axis
        raw = pd.concat(frames, axis=0)

        # Keep only numeric columns
        numeric = raw.select_dtypes(include="number")
        dropped_non_numeric = set(raw.columns) - set(numeric.columns)
        if dropped_non_numeric:
            print(f"[INFO] Removed non-numeric columns: {sorted(dropped_non_numeric)}")
        raw = numeric

        # Guard index: remove exact duplicates, then sort
        if not raw.index.is_unique:
            dupes = raw.index[raw.index.duplicated()].unique()
            raw = raw[~raw.index.duplicated(keep="first")]
            print(f"[INFO] Removed {len(dupes)} duplicate time index entries")
        raw.sort_index(inplace=True)

        # Identify columns with >50% missing values and drop them
        missing_frac = raw.isna().mean(axis=0)
        cols_to_drop = missing_frac[missing_frac > self.MISSING_THRESH].index
        if len(cols_to_drop):
            raw.drop(columns=cols_to_drop, inplace=True)
            print(
                f"[INFO] Removed {len(cols_to_drop)} columns with > {100*self.MISSING_THRESH:.0f}% missing data"
            )

        # Now impute the remaining missing values
        raw.interpolate(method="linear", axis=0, inplace=True)
        raw.ffill(inplace=True)
        raw.bfill(inplace=True)

        # Assign and sanity‐check
        self.df = raw
        n_missing = self.df.isna().sum().sum()
        assert n_missing == 0, f"Loading Failed! Found {n_missing} NaNs."
        print(
            "[INFO] Traffic data loaded and imputed successfully - no NaN values remain"
        )

    def _split(self) -> None:
        """Split the data into train, validation, and test sets."""
        sensors = list(self.df.columns)
        rng = np.random.default_rng(self.random_state)
        rng.shuffle(sensors)
        n = len(sensors)
        t, v = [
            int(n * r)
            for r in (self.SPLIT_RATIOS["train"], self.SPLIT_RATIOS["validation"])
        ]
        self.train_sensors = sensors[:t]
        self.validation_sensors = sensors[t : t + v]
        self.test_sensors = sensors[t + v :]

    def _compute_stats(self) -> None:
        """Compute global statistics for normalization over the entire training subset."""
        sub_df = self.df[self.train_sensors]
        assert not sub_df.isna().values.any(), "Found NaNs while computing statistics."
        arr = sub_df.to_numpy()  # shape (T, n_sensors)
        self.stats = {
            "min": arr.min(),
            "max": arr.max(),
            "mean": arr.mean(),
            "std": arr.std(),  # population std (ddof=0)
        }

    def _normalize(self) -> None:
        """Apply normalization to the dataset based on selected method."""
        if self.normalize == "minmax":
            lo, hi = self.stats["min"], self.stats["max"]
            self.df = (self.df - lo) / (hi - lo)
        elif self.normalize == "zscore":
            mu, std = self.stats["mean"], self.stats["std"]
            self.df = (self.df - mu) / (std if std > 0.01 else 1.0)
        assert not self.df.isna().values.any(), "Normalizing Failed! Found NaNs."

    def _create_windows(self) -> None:
        """Divide the time series data into non-overlapping windows."""
        print(f"[INFO] Creating windows of {self.window_size} {self.time_unit}")

        if self.steps_per_window < 1:
            raise ValueError("[ERROR] Window too small for 5-min frequency.")

        # Get the appropriate sensors for this subset
        subset_sensors = getattr(self, f"{self.subset}_sensors")
        if not subset_sensors:
            raise ValueError(f"[ERROR] Empty sensor list")
        data_arr = self.df[subset_sensors].to_numpy()

        T, num_sensors = data_arr.shape
        N_w = T // self.steps_per_window  # number of full windows

        print(
            f"[INFO] Segmenting time series data of {num_sensors} sensors into "
            f"{N_w} non-overlapping windows from {T} total time steps per sensor."
        )

        # Trim to full windows and reshape: (W, N_w * num_sensors)
        data_arr = data_arr[: N_w * self.steps_per_window]
        data_arr = einops.rearrange(
            data_arr, "(N_w w) N_s -> w (N_w N_s)", N_w=N_w, w=self.steps_per_window
        )

        # Create base minutes time index
        minutes = np.arange(self.steps_per_window) * 5

        # Convert to specified time unit
        if self.time_unit == "hour":
            time_index = minutes / 60.0
        elif self.time_unit == "day":
            time_index = minutes / (60.0 * 24)
        else:  # "minute"
            time_index = minutes

        # Create DataFrame with properly scaled time index
        self.windows_df = pd.DataFrame(
            data_arr,
            index=time_index,
        )

        # Apply subsampling if requested
        if self.subsample_factor > 1:
            original_shape = self.windows_df.shape
            self.windows_df = self.windows_df.iloc[::self.subsample_factor]
            print(
                f"[INFO] Subsampled windows from {original_shape[0]} to {self.windows_df.shape[0]} "
                f"time steps (factor={self.subsample_factor})"
            )

        print(
            f"[INFO] Created a dataframe of windows with shape {self.windows_df.shape} "
            f"form {self.subset} sensors."
        )

    def _make_cache_key(self) -> str:
        """Generate a unique key based on the dataset parameters."""
        # Create a string with all the parameters that affect the processed data
        params_str = (
            f"area={self.area}:"
            f"years={'_'.join(str(yr) for yr in sorted(self.years))}:"
            f"normalize={self.normalize}:"
            f"window_size={self.window_size}:"
            f"time_unit={self.time_unit}:"
            f"random_state={self.random_state}:"
            f"subsample_factor={self.subsample_factor}"
        )
        return hashlib.md5(params_str.encode()).hexdigest()

    def _save_cache(self) -> bool:
        """Save processed data and statistics to cache files."""
        try:
            print("[INFO] Saving data cache...")

            # Create cache data structure with all necessary information
            cache_data = {
                "area": self.area,
                "years": self.years,
                "normalize": self.normalize,
                "window_size": self.window_size,
                "time_unit": self.time_unit,
                "random_state": self.random_state,
                "subsample_factor": self.subsample_factor,
                "df": self.df,  # The processed dataframe
                "train_sensors": self.train_sensors,
                "validation_sensors": self.validation_sensors,
                "test_sensors": self.test_sensors,
            }

            # Cache statistics separately
            cache_stats = {"stats": self.stats}

            # If somehow a directory is here, remove it so we can write a file
            if self.cache_data_path.exists() and self.cache_data_path.is_dir():
                shutil.rmtree(self.cache_data_path)
            if self.cache_stats_path.exists() and self.cache_stats_path.is_dir():
                shutil.rmtree(self.cache_stats_path)

            ensure_dir(self.cache_data_path.parent)
            ensure_dir(self.cache_stats_path.parent)

            with open(self.cache_data_path, "wb") as f:
                pickle.dump(cache_data, f)
            with open(self.cache_stats_path, "wb") as f:
                pickle.dump(cache_stats, f)

            print(f"[INFO] Saved cached data to {self.cache_data_path}")

            return True

        except Exception as e:
            print(f"[ERROR] Error saving cached data: {str(e)}")
            return False

    def _load_cache(self) -> bool:
        """Load processed data and statistics from cache files if available."""
        # If either path is a directory, treat as "no cache"
        for p in (self.cache_data_path, self.cache_stats_path):
            if p.exists() and p.is_dir():
                print(f"[WARNING] Cache path is directory, clearing: {p}")
                shutil.rmtree(p)

        if not self.cache_data_path.exists() or not self.cache_stats_path.exists():
            return False

        try:
            print(f"[INFO] Loading traffic data from cache: {self.cache_data_path}")

            with open(self.cache_data_path, "rb") as f:
                cached_data = pickle.load(f)

            with open(self.cache_stats_path, "rb") as f:
                cached_stats = pickle.load(f)

            # Verify cached data has the expected parameters
            for attr in (
                "area",
                "years",
                "normalize",
                "window_size",
                "time_unit",
                "random_state",
                "subsample_factor",
            ):  # type: ignore
                if getattr(self, attr) != cached_data.get(attr):
                    print("[INFO] Cache parameters mismatch - regenerating dataset")
                    return False

            # Load data from cache
            print("[INFO] Cache parameters match - loading cached data")

            # Load data from cache
            self.df = cached_data["df"]
            self.train_sensors = cached_data["train_sensors"]
            self.validation_sensors = cached_data["validation_sensors"]
            self.test_sensors = cached_data["test_sensors"]
            self.stats = cached_stats["stats"]

            # Create windows for the current subset
            print("[INFO] Creating time windows from cached data")

            self._create_windows()
            return True

        except Exception as e:
            print(f"[ERROR] Failed to load cached data: {str(e)}")
            return False

    def _download(self, target_dir: str | Path) -> None:
        dataset_url = "https://www.kaggle.com/api/v1/datasets/download/liuxu77/largest"
        target = Path(target_dir)
        zip_path = target / "largest.zip"

        try:
            # 1. Ensure target exists
            target.mkdir(parents=True, exist_ok=True)

            # 2. Download directly to target directory using curl
            if not zip_path.exists():
                print(f"[INFO] Downloading traffic dataset to: {zip_path}")
                result = subprocess.run(
                    ["curl", "-L", "-o", str(zip_path), dataset_url],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                print("[INFO] Download completed successfully")
            else:
                print(f"[INFO] Using existing download: {zip_path}")

            # 3. Extract the zip file
            print(f"[INFO] Extracting traffic data files to: {target}")
            with zipfile.ZipFile(zip_path, "r") as zip_ref:
                # Get list of files for progress tracking
                file_list = zip_ref.namelist()
                for file in tqdm(file_list, desc="Extracting files", unit="file"):
                    zip_ref.extract(file, path=target)

            # 4. Clean up - remove the zip file after extraction
            zip_path.unlink()
            print(f"[INFO] Cleaned up download archive: {zip_path}")

        except subprocess.CalledProcessError as e:
            print(f"[ERROR] Download failed: {e}", file=sys.stderr)
            print(f"[ERROR] Download output: {e.stdout}", file=sys.stderr)
            print(f"[ERROR] Download error details: {e.stderr}", file=sys.stderr)
            raise
        except Exception as e:
            print(
                f"[ERROR] Failed during download and extraction: {e}", file=sys.stderr
            )
            raise

    @property
    def steps_per_window(self) -> int:
        """Number of time steps in each rolling window."""
        unit_to_min = {"minute": 1, "hour": 60, "day": 1440}
        return (self.window_size * unit_to_min[self.time_unit]) // 5

    def __len__(self) -> int:
        """Return the number of windows in the dataset."""
        return self.windows_df.shape[1]

    def __getitem__(self, idx: int | list[int]) -> pd.DataFrame:
        """Get a specific window by index."""
        return self.windows_df.iloc[:, idx]

    @classmethod
    def clear_cache(cls, key: str = None) -> int:
        """Clear the cache files."""
        if not cls.CACHE_DIR.exists():
            return 0
        removed = 0
        for f in cls.CACHE_DIR.iterdir():
            if f.is_file() and f.suffix == ".pkl" and (key is None or key in f.name):
                f.unlink()
                removed += 1
        return removed

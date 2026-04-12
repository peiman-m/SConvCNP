import itertools
import os
from collections import OrderedDict
from collections.abc import Iterable
from typing import Any

import hiyapyco
from omegaconf import DictConfig, OmegaConf


def _dump_config(
    config: str | list[str] | dict, default_flow_style: bool = True
) -> str:
    """
    Converts a configuration into a YAML string.

    Args:
        config (str | list[str] | dict): The configuration to dump. Can be:
            - A YAML string.
            - A list of YAML strings.
            - A dictionary.

    Returns:
        str: The dumped YAML string.

    Raises:
        TypeError: If the input is not a string, list of strings, or dictionary.
    """
    if not isinstance(config, (str, list, dict)):
        raise TypeError("config must be a string, a list of strings, or a dictionary.")
    return hiyapyco.dump(config, default_flow_style=default_flow_style)


def _load_config(path: str | list[str]) -> dict:
    """
    Loads and merges YAML configurations from one or more paths.

    Args:
        path (str | list[str]): Path to a YAML file or a list of paths.

    Returns:
        dict: The merged configuration as a dictionary.

    Raises:
        TypeError: If the input is not a string or a list of strings.
        FileNotFoundError: If any of the specified paths do not exist.
    """
    if not isinstance(path, (str, list)):
        raise TypeError("path must be a string or a list of strings.")

    if isinstance(path, list) and not all(isinstance(p, str) for p in path):
        raise TypeError(
            "Each element in the list must be a string representing a file path."
        )

    try:
        return hiyapyco.load(
            path, method=hiyapyco.METHOD_MERGE, usedefaultyamlloader=True
        )
    except Exception as e:
        raise ValueError(f"Failed to load configuration from {path}. Error: {e}")


def _merge_configs(configs: list[dict] | list[str] | list[list[str]]) -> dict:
    """
    Merges multiple configurations into a single dictionary.

    Args:
        configs (list[dict] | list[str] | list[list[str]]): A list containing:
            - dictionaries: Direct Python dictionaries.
            - Strings: Paths to YAML configuration files.
            - lists of strings: lists of YAML configuration strings.

    Returns:
        dict: The merged configuration as a dictionary.

    Raises:
        TypeError: If the input is not a valid list of dictionaries,
            strings, or lists of strings.
    """
    if not isinstance(configs, list):
        raise TypeError(
            "configs must be a list of dictionaries, strings, or lists of strings."
        )

    processed_configs = []
    for config in configs:
        if (
            isinstance(config, dict)
            or isinstance(config, str)
            or (isinstance(config, list) and all(isinstance(c, str) for c in config))
        ):
            # Direct dictionary or YAML string or list of strings
            processed_configs.append(_dump_config(config))
        else:
            raise TypeError(
                "Each element in configs must be a dictionary, a string (file path), "
                "or a list of strings (YAML configurations)."
            )

    # Merge the processed configurations
    return _load_config(processed_configs)


def _create_default_config() -> DictConfig:
    """
    Creates a default configuration for an experiment.

    Returns:
        DictConfig: An OmegaConf dictionary containing default configuration values.
    """
    default_config = {
        "misc": {
            # Experiment Naming and Organization
            "experiment_name": "default-experiment",
            "model_run_name": "default-run",
            # Logging Configuration
            "wandb_logging_enabled": True,  # Master toggle for W&B logging
            "wandb_user": None,  # W&B username
            "project": "${.experiment_name}",  # Project name (defaults to experiment name)
            "name": "${.model_run_name}",  # Run name (defaults to model run name)
            # Directory structure for local artifacts
            "artifacts_dir": "artifacts/${.experiment_name}/model=${.model_run_name}/seed=${.seed}",
            "checkpoint_dirpath": "${.artifacts_dir}/checkpoints",
            "metrics_dirpath": "${.artifacts_dir}/metrics",
            "plots_dirpath": "${.artifacts_dir}/plots",
            "wandb_save_dir_train": "${.artifacts_dir}/train",
            "wandb_save_dir_eval": "${.artifacts_dir}/eval",
            # Core Settings
            "seed": 0,  # Random seed for reproducibility
            "epochs": 1,  # Number of training epochs
            "num_workers": 1,  # Number of workers for data loading
            "num_eval_workers": 1,  # Number of workers for validation data loading
            # Training Settings
            "gradient_clip_val": 0.5,  # Gradient clipping value
            "check_validation_every_n_epoch": 1,  # Validation frequency in epochs
            "enable_progress_bar": True,  # Enable progress bar during training
            # Logging and plotting
            "log_interval": 10,  # Logging interval during training
            "plot_interval": 1,  # Interval for plotting results
            "plot_fn": None,  # Function for plotting model's predictions
            "num_plots": 5,  # Number of plots to generate
            # Hardware and Performance
            "hardware_callback": True,  # Use hardware-specific callbacks
            # Checkpointing Configuration
            "checkpointing": {
                # Master controls
                "enabled": True,  # Master toggle for all checkpointing
                "local": True,  # Enable/disable local checkpointing
                "wandb_save": False,  # Enable/disable saving checkpoints in wandb
                # Resume configuration
                "resume": {
                    "enabled": False,  # Enable/disable resuming from checkpoint
                    "checkpoint_path": None,  # Path to checkpoint file (local path or wandb artifact)
                },
                # Last checkpoint configuration
                "last": {
                    "enabled": True,  # Enable/disable saving most recent epoch as 'last.ckpt'
                },
                # Periodic checkpoint configuration
                "periodic": {
                    "enabled": False,  # Enable/disable periodic checkpointing
                    "every_n_epochs": None,  # Save periodic checkpoints every N epochs
                },
                # General checkpoint settings
                "enable_version_counter": False,  # Add version to duplicate checkpoint filenames
                "save_weights_only": True,  # Only the model's weights will be saved
            },
            "default_lightning_logger": True,  # Enable/disable PyTorch Lightning's default local log files
        }
    }
    return OmegaConf.create(default_config)


def _deep_convert_dict(layer: Any) -> Any:
    """
    Recursively converts OrderedDict instances to regular dicts within nested structures.

    Args:
        layer (Any): The input data structure, which can be a dictionary,
            OrderedDict, or any other type.

    Returns:
        Any: The data structure with all OrderedDict instances converted to dicts.
    """
    if isinstance(layer, OrderedDict):
        # Convert OrderedDict to a regular dict
        layer = dict(layer)

    if isinstance(layer, dict):
        # Recursively process all key-value pairs in the dictionary
        return {key: _deep_convert_dict(value) for key, value in layer.items()}

    return layer


def _product_resolver(
    target: str, param_dict: dict[str, list[Any]]
) -> list[dict[str, Any]]:
    """
    Creates a list of object configurations by computing the Cartesian product
    of parameter values, combining them with a specified target path.

    Args:
        target (str): The `_target_` path for object initialization.
        param_dict (dict[str, list[Any]]): dictionary where keys are parameter names
            and values are lists of possible values for those parameters.

    Returns:
        list[dict[str, Any]]: A list of dictionaries, each representing a unique combination
        of parameters and the target path.

    Raises:
        TypeError: If any value in `param_dict` is not iterable.
    """
    if not isinstance(param_dict, dict):
        raise TypeError("param_dict must be a dictionary.")

    # Ensure all values in param_dict are lists or other iterables
    names = list(param_dict.keys())
    value_lists = []
    for name in names:
        value = param_dict[name]
        if not isinstance(value, Iterable) or isinstance(value, (str, bytes)):
            raise TypeError(
                f"All values in param_dict must be iterable (excluding strings). "
                f"Got: {type(value)}"
            )
        value_lists.append(value if isinstance(value, list) else [value])

    # Generate combinations using itertools.product
    combinations = itertools.product(*value_lists)

    # Construct the resulting list of dictionaries
    return [{"_target_": target, **dict(zip(names, combo))} for combo in combinations]


def _range_resolver(*args):
    """
    Custom resolver for generating ranges with default values for missing arguments.

    Args:
        *args: Variable number of arguments:
            - If 1 argument is provided: `stop`
            - If 2 arguments are provided: `start`, `stop`
            - If 3 arguments are provided: `start`, `stop`, `step`

    Returns:
        list[int]: A list of integers generated by the Python `range()` function.

    Raises:
        ValueError: If the number of arguments is not 1, 2, or 3.
    """
    if len(args) == 1:
        start, stop, step = 0, int(args[0]), 1
    elif len(args) == 2:
        start, stop, step = int(args[0]), int(args[1]), 1
    elif len(args) == 3:
        start, stop, step = int(args[0]), int(args[1]), int(args[2])
    else:
        raise ValueError(
            "range resolver expects 1, 2, or 3 arguments (stop, or start, stop, [step])."
        )

    return list(range(start, stop, step))


def _extract_config(
    raw_config: str | dict,
    config_changes: list[str] | None = None,
    combine_default: bool = True,
) -> tuple[DictConfig, dict]:
    """
    Extracts a configuration by merging a raw config file or dictionary with
    optional changes and defaults.

    Args:
        raw_config (str | dict): The raw configuration, either as a file path
            to a YAML file or as a dictionary.
        config_changes (list[str] | None = None): A list of configuration changes
            provided as CLI-style arguments (e.g., ["key1=value1", "key2=value2"]).
        combine_default (bool): Whether to combine the raw configuration with
            a default configuration.

    Returns:
        tuple[DictConfig, dict]:
            - A `dictConfig` object containing the merged configuration.
            - A plain dictionary (`dict`) representing the resolved configuration.

    Raises:
        TypeError: If `raw_config` is not a string or dictionary.
        FileNotFoundError: If `raw_config` is a string but the file cannot be found.
    """
    # Register necessary resolvers only if not already registered
    if not OmegaConf.has_resolver("eval"):
        OmegaConf.register_new_resolver("eval", eval)
    if not OmegaConf.has_resolver("product"):
        OmegaConf.register_new_resolver("product", _product_resolver)
    if not OmegaConf.has_resolver("range"):
        OmegaConf.register_new_resolver("range", _range_resolver)

    # Load raw configuration
    if isinstance(raw_config, str):
        try:
            config = OmegaConf.load(raw_config)
        except FileNotFoundError:
            raise FileNotFoundError(f"Configuration file not found: {raw_config}")
    elif isinstance(raw_config, dict):
        config = OmegaConf.create(raw_config)
    else:
        raise TypeError("raw_config must be a string (file path) or a dictionary.")

    # Combine with default configuration if required
    if combine_default:
        default_config = _create_default_config()
        config = OmegaConf.merge(default_config, config)

    # Apply configuration changes from CLI-style arguments
    if config_changes:
        cli_config = OmegaConf.from_cli(config_changes)
        config = OmegaConf.merge(config, cli_config)

    # Convert the resolved configuration to a dictionary
    config_dict = OmegaConf.to_container(config, resolve=True)

    return config, config_dict


def _resolve_included_configs(config_path: str) -> dict[str, Any]:
    """
    Resolves and merges configurations from included config files specified within
    a parent config file. The `include` field in the parent config must contain
    a list of file paths to additional configuration files.

    Args:
        config_path (str): Path to the parent configuration file.

    Returns:
        dict[str, Any]: Merged configuration as a dictionary after resolving all included files.

    Raises:
        FileNotFoundError: If a specified config file does not exist.
        ValueError: If the `include` field is not a list or contains invalid entries.
    """

    def load_and_merge_includes(
        config: dict[str, Any], base_path: str
    ) -> dict[str, Any]:
        while "include" in config:
            include_field = config.pop("include")

            if not include_field:
                continue

            if not isinstance(include_field, list):
                raise ValueError("The 'include' field must be a list of file paths.")

            for entry in include_field:
                if not isinstance(entry, str):
                    raise ValueError(
                        "Each entry in the 'include' list must "
                        "be a string representing a file path."
                    )

                # Resolve relative paths
                entry_path = (
                    os.path.abspath(os.path.join(base_path, entry))
                    if not os.path.isabs(entry)
                    else entry
                )

                if not os.path.exists(entry_path):
                    raise FileNotFoundError(
                        f"Included config file does not exist: {entry_path}"
                    )

                # Load and merge the included config
                included_config = _load_config(entry_path)
                config = _merge_configs([config, included_config])

        return config

    # Load the parent config
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Parent config file does not exist: {config_path}")

    parent_config = _load_config(config_path)
    base_path = os.path.dirname(config_path)

    # Resolve and merge includes recursively
    resolved_config = load_and_merge_includes(parent_config, base_path)

    return resolved_config


def process_configs(config_paths: list[str], config_changes: list[str]) -> dict:
    """
    Resolves and merges configurations from multiple files, applies command-line
    configuration changes, and converts the final configuration into a dictionary.

    Args:
        config_paths (list[str]): list of paths to configuration files.
        config_changes (list[str]): list of configuration changes from the command line.

    Returns:
        dict: The final configuration dictionary after resolution and conversion.

    Raises:
        FileNotFoundError: If any of the configuration files in `config_paths` do not exist.
        ValueError: If the resolved configurations are invalid or cannot be merged.
    """
    if not isinstance(config_paths, list) or not all(
        isinstance(path, str) for path in config_paths
    ):
        raise TypeError(
            "config_paths must be a list of strings " "representing file paths."
        )

    if not isinstance(config_changes, list) or not all(
        isinstance(change, str) for change in config_changes
    ):
        raise TypeError(
            "config_changes must be a list of strings "
            "representing configuration changes."
        )

    # Resolve and merge configurations from all paths
    resolved_configs = []
    for path in config_paths:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Configuration file not found: {path}")
        resolved_configs.append(_resolve_included_configs(path))

    # Merge all resolved configurations
    try:
        merged_config = _merge_configs(resolved_configs)
    except Exception as e:
        raise ValueError(f"Failed to merge configurations: {e}")

    # Convert merged config to a raw dictionary
    raw_config = _deep_convert_dict(merged_config)

    # Extract and apply final configuration changes
    try:
        final_config, _ = _extract_config(raw_config, config_changes)
    except Exception as e:
        raise ValueError(f"Failed to extract configuration: {e}")

    # Convert final configuration to a dictionary
    final_config_dict = _deep_convert_dict(final_config)

    return final_config_dict

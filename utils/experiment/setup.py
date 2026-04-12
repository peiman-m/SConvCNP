import argparse
import os
import platform
import psutil
from collections.abc import Callable

import lightning.pytorch as pl
import torch
import wandb
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from ..data.base import BaseDataGenerator
from .config_utils import process_configs
from .lightning_wrapper import LogPerformanceCallback, TaggedModelCheckpoint
from .utils import ensure_directory_exists


def initialize_experiment() -> DictConfig:
    """Initialize an experiment with configurations and optional arguments."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=str,
        nargs="+",
        help="Path(s) to YAML config files (e.g., base.yaml overrides.yaml)",
    )
    parser.add_argument(
        "--wandb-run-id", 
        type=str, 
        help="Weights & Biases run ID for logging."
    )
    args, config_changes = parser.parse_known_args()

    config_changes = [
        entry[2:] if entry.startswith("--") else entry
        for entry in config_changes
        if entry.lstrip("--")
    ]

    config = process_configs(args.config, config_changes)
    # print(OmegaConf.to_yaml(config))

    # Instantiate experiment and load checkpoint.
    pl.seed_everything(config.misc.seed)
    experiment = instantiate(config)
    experiment.config = config
    pl.seed_everything(experiment.misc.seed)

    # Store the wandb run ID in the experiment configuration if provided
    if args.wandb_run_id:
        experiment.misc.wandb_run_id = args.wandb_run_id
        print(f"Using provided wandb run ID: {args.wandb_run_id}")

    # Create directories from default config
    checkpointing_config = getattr(experiment.misc, "checkpointing", {})
    checkpointing_enabled = checkpointing_config.get("enabled", False)
    local_checkpoint = checkpointing_config.get("local", False)
    wandb_logging = getattr(experiment.misc, "wandb_logging_enabled", False)

    # Only create checkpoint directory if checkpointing is
    # enabled and local_checkpoint is True
    if (
        checkpointing_enabled
        and local_checkpoint
        and hasattr(experiment.misc, "checkpoint_dirpath")
    ):
        ensure_directory_exists(experiment.misc.checkpoint_dirpath)

    # Create metrics directory if needed and not using wandb
    if hasattr(experiment.misc, "metrics_dirpath"):
        ensure_directory_exists(experiment.misc.metrics_dirpath)

    # Create plots directory if plots function is defined
    if hasattr(experiment.misc, "plots_dirpath") and getattr(
        experiment.misc, "plot_fn", None
    ):
        ensure_directory_exists(experiment.misc.plots_dirpath)

    # Create wandb directory if using wandb
    if wandb_logging and hasattr(experiment.misc, "wandb_save_dir_train"):
        ensure_directory_exists(experiment.misc.wandb_save_dir_train)

    return experiment


def initialize_callbacks(experiment: DictConfig) -> list[pl.callbacks.Callback]:
    """Creates a list of callbacks based on experiment configuration.

    Sets up checkpointing callbacks using the nested config structure:

    ```yaml
    misc:
      checkpointing:
        enabled: true              # Master toggle
        local: true               # Enable local checkpointing
        last:
          enabled: true           # Enable saving most recent epoch as 'last.ckpt'
        periodic:
          enabled: false          # Enable periodic checkpointing
          save_top_k: -1         # Number to keep (-1 for all)
          every_n_epochs: 10     # Save frequency
    ```

    1. **Last checkpoint**: Saves the most recent epoch as 'last.ckpt'
       - Control: `checkpointing.last.enabled` (default: True)
       - Always overwrites previous 'last.ckpt'

    2. **Periodic**: Optional interval-based saves every N epochs
       - Control: `checkpointing.periodic.enabled` (default: False)
       - Saved at the end of each training epoch
       - Note: Due to `save_top_k=-1`, each epoch checkpoint is saved separately
         and not overwritten. To overwrite checkpoints, manually set `save_top_k=1`

    Also includes optional hardware performance monitoring callback.
    """
    callbacks: list[pl.callbacks.Callback] = []

    # ensure the flag always exists
    experiment.misc.default_lightning_logger = False

    # Check if checkpointing is enabled at all
    checkpointing_config = getattr(experiment.misc, "checkpointing", {})
    if checkpointing_config.get("enabled", False):
        # Local checkpointing
        if checkpointing_config.get("local", False):
            # Set up checkpoint directory
            checkpoint_dirpath = getattr(
                experiment.misc,
                "checkpoint_dirpath",
                os.path.join("artifacts", "checkpoints"),
            )

            # Get checkpoint settings
            last_config = checkpointing_config.get("last", {})
            periodic_config = checkpointing_config.get("periodic", {})

            save_weights_only = checkpointing_config.get("save_weights_only", True)
            version = checkpointing_config.get("enable_version_counter", False)

            # 1. Create checkpoint callback for saving most recent epoch as 'last.ckpt' (if enabled)
            if last_config.get("enabled", True):
                last_checkpoint_callback = TaggedModelCheckpoint(
                    dirpath=checkpoint_dirpath,
                    filename="last",  # Will create 'last.ckpt'
                    save_top_k=1,  # Keep only the most recent
                    every_n_epochs=1,  # Save every epoch
                    enable_version_counter=version,
                    verbose=False,
                    save_weights_only=save_weights_only,
                    tag="last",
                )
                callbacks.append(last_checkpoint_callback)

            # 2. Create ModelCheckpoint for periodic checkpoints (if enabled)
            if periodic_config.get("enabled", False):
                save_every_n_epochs = periodic_config.get("every_n_epochs", None)
                if save_every_n_epochs is not None and save_every_n_epochs > 0:
                    periodic_checkpoint_callback = TaggedModelCheckpoint(
                        dirpath=checkpoint_dirpath,
                        filename="{epoch}",  # Clear naming for periodic saves
                        every_n_epochs=save_every_n_epochs,  # Save every N epochs
                        enable_version_counter=version,
                        save_top_k=-1,  # Keep all periodic checkpoints
                        verbose=False,
                        save_weights_only=save_weights_only,
                        tag="periodic",
                    )
                    callbacks.append(periodic_checkpoint_callback)

    # Hardware performance monitoring
    if getattr(experiment.misc, "hardware_callback", False):
        callbacks.append(LogPerformanceCallback())

    if callbacks:
        experiment.misc.default_lightning_logger = True

    return callbacks


def initialize_logger(experiment: DictConfig) -> pl.loggers.Logger | bool:
    """Initializes the W&B logger based on experiment configuration."""
    # Initialize wandb only when explicitly enabled for metrics logging
    if getattr(experiment.misc, "wandb_logging_enabled", False):
        # Configure WandB logger with options based on checkpoint configuration
        checkpointing_config = getattr(experiment.misc, "checkpointing", {})
        log_model = False
        if checkpointing_config.get("enabled", False) and checkpointing_config.get("wandb_save", False):
            log_model = True  # Only log model to wandb if explicitly requested

        # Configure WandB logger
        wandb_options = {
            "project": experiment.misc.project,
            "name": experiment.misc.name,
            "config": OmegaConf.to_container(experiment.config),
            "log_model": log_model,
        }

        # optional save_dir for all W&B metadata & tensorboard logs
        if save_dir := getattr(experiment.misc, "wandb_save_dir_train", None):
            wandb_options["save_dir"] = save_dir

        # any extra W&B settings
        if settings := getattr(experiment.misc, "wandb_settings", None):
            wandb_options["settings"] = settings

        return pl.loggers.WandbLogger(**wandb_options)

    # Whether to use lightning default local logger for logs without wandb
    return experiment.misc.default_lightning_logger


def create_dataloader(
    generator: BaseDataGenerator,
    num_workers: int,
    worker_init_fn: Callable | None = None,
) -> torch.utils.data.DataLoader:
    """Creates a DataLoader with common configurations."""
    return torch.utils.data.DataLoader(
        generator,
        batch_size=None,
        num_workers=num_workers,
        worker_init_fn=worker_init_fn if num_workers > 0 else None,
        persistent_workers=num_workers > 0,
        pin_memory=True,
    )


def adjust_num_batches(worker_id: int | None = None) -> int:
    """
    Adjust the number of batches for a worker in a
    distributed data loading scenario.

    This function reduces the number of batches processed
    by each worker to ensure even distribution of work across
    all available workers.

    Args:
        worker_id (int, optional): ID of the worker.
            Primarily used for logging. If None, will
            be derived from worker info.

    Returns:
        int: The adjusted number of batches for this worker.

    Raises:
        RuntimeError: If called outside of a DataLoader worker context.
    """
    worker_info = torch.utils.data.get_worker_info()

    if worker_info is None:
        raise RuntimeError(
            "This function must be called from within a DataLoader worker."
        )

    # Use worker_info.id if worker_id was not provided
    worker_id = worker_info.id if worker_id is None else worker_id

    num_batches = worker_info.dataset.num_batches
    num_workers = worker_info.num_workers

    # Handle the case where num_batches is not divisible by num_workers
    # This ensures the last few batches aren't missed
    base_batches = num_batches // num_workers
    remainder = num_batches % num_workers

    # Distribute the remainder batches among the first 'remainder' workers
    adjusted_num_batches = base_batches + (1 if worker_id < remainder else 0)

    # Only log if there's an actual adjustment
    if adjusted_num_batches != num_batches:
        print(
            f"Worker {worker_id}: Adjusting num_batches "
            f"from {num_batches} to {adjusted_num_batches}"
        )

    # Update the dataset's batch count
    worker_info.dataset.num_batches = adjusted_num_batches

    return adjusted_num_batches


def log_hardware_info(logger: pl.loggers.Logger | None = None) -> None:
    """Log available hardware information and the hardware being used for training."""
    print("\n" + "="*50)
    print("HARDWARE INFORMATION")
    print("="*50)
    
    # Collect hardware information
    hardware_info = {}
    
    # System information
    hardware_info["platform"] = f"{platform.system()} {platform.release()}"
    hardware_info["architecture"] = platform.machine()
    hardware_info["processor"] = platform.processor()
    print(f"Platform: {hardware_info['platform']}")
    print(f"Architecture: {hardware_info['architecture']}")
    print(f"Processor: {hardware_info['processor']}")
    
    # CPU information
    cpu_count = psutil.cpu_count(logical=False)
    logical_cpu_count = psutil.cpu_count(logical=True)
    hardware_info["cpu_cores_physical"] = cpu_count
    hardware_info["cpu_cores_logical"] = logical_cpu_count
    print(f"CPU Cores: {cpu_count} physical, {logical_cpu_count} logical")
    
    # Memory information
    memory = psutil.virtual_memory()
    hardware_info["total_ram_gb"] = round(memory.total / (1024**3), 1)
    hardware_info["available_ram_gb"] = round(memory.available / (1024**3), 1)
    print(f"Total RAM: {hardware_info['total_ram_gb']} GB")
    print(f"Available RAM: {hardware_info['available_ram_gb']} GB")
    
    # GPU information
    if torch.cuda.is_available():
        hardware_info["cuda_available"] = True
        hardware_info["cuda_version"] = torch.version.cuda
        hardware_info["cuda_device_count"] = torch.cuda.device_count()
        hardware_info["gpu_devices"] = []
        
        print(f"CUDA Available: Yes")
        print(f"CUDA Version: {hardware_info['cuda_version']}")
        print(f"Number of CUDA devices: {hardware_info['cuda_device_count']}")
        
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            gpu_info = {
                "name": props.name,
                "memory_gb": round(props.total_memory / (1024**3), 1),
                "compute_capability": f"{props.major}.{props.minor}"
            }
            hardware_info["gpu_devices"].append(gpu_info)
            print(f"  GPU {i}: {gpu_info['name']}")
            print(f"    Memory: {gpu_info['memory_gb']} GB")
            print(f"    Compute Capability: {gpu_info['compute_capability']}")
    else:
        hardware_info["cuda_available"] = False
        print("CUDA Available: No")
    
    # MPS (Apple Silicon) information
    hardware_info["mps_available"] = torch.backends.mps.is_available()
    if hardware_info["mps_available"]:
        print("MPS Available: Yes (Apple Silicon)")
    else:
        print("MPS Available: No")
    
    print("="*50)
    
    # Log to the provided logger or fallback to wandb
    if logger and hasattr(logger, 'experiment') and hasattr(logger.experiment, 'log'):
        logger.experiment.log({"hardware_info": hardware_info})
    elif wandb.run is not None:
        wandb.log({"hardware_info": hardware_info})


def log_training_config(
    trainer: pl.Trainer, 
    train_data_gen: BaseDataGenerator, 
    validation_data_gen: BaseDataGenerator, 
    epochs: int, 
    logger: pl.loggers.Logger | None = None,
) -> None:
    """Log training configuration information."""
    print(f"Training Configuration:")
    
    # Collect training configuration
    training_config = {}
    training_config["accelerator"] = trainer.accelerator.__class__.__name__
    training_config["num_devices"] = trainer.num_devices
    training_config["max_epochs"] = epochs
    training_config["train_batches_per_epoch"] = train_data_gen.num_batches
    training_config["validation_batches_per_epoch"] = validation_data_gen.num_batches
    
    print(f"  Accelerator: {training_config['accelerator']}")
    print(f"  Devices: {training_config['num_devices']}")
    print(f"  Max Epochs: {training_config['max_epochs']}")
    print(f"  Train Batches per Epoch: {training_config['train_batches_per_epoch']}")
    print(f"  Validation Batches per Epoch: {training_config['validation_batches_per_epoch']}")
    print("="*50 + "\n")
    
    # Log to the provided logger or fallback to wandb
    if logger and hasattr(logger, 'experiment') and hasattr(logger.experiment, 'log'):
        logger.experiment.log({"training_config": training_config})
    elif wandb.run is not None:
        wandb.log({"training_config": training_config})
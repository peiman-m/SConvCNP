import os

import lightning.pytorch as pl
import torch
import wandb

from utils.experiment.lightning_wrapper import LitWrapper
from utils.experiment.setup import (
    adjust_num_batches,
    create_dataloader,
    initialize_callbacks,
    initialize_experiment,
    initialize_logger,
    log_hardware_info,
    log_training_config,
)


def main():
    experiment = initialize_experiment()
    model = experiment.model
    train_data_gen = experiment.generators.train
    validation_data_gen = experiment.generators.validation
    optimizer = experiment.optimizer(model.parameters())
    epochs = experiment.misc.epochs

    # Create dataloaders
    worker_init_fn = getattr(experiment.misc, "worker_init_fn", adjust_num_batches)

    train_dataloader = create_dataloader(
        generator=train_data_gen,
        num_workers=experiment.misc.num_workers,
        worker_init_fn=worker_init_fn,
    )
    validation_dataloader = create_dataloader(
        generator=validation_data_gen,
        num_workers=experiment.misc.num_eval_workers,
        worker_init_fn=worker_init_fn,
    )

    # Get checkpointing configuration
    checkpointing_config = getattr(experiment.misc, "checkpointing", {})

    # Model Initialization
    ckpt_file = None

    # Check if checkpoint resumption is enabled and a checkpoint path is specified
    resume_config = checkpointing_config.get("resume", {})
    resume_enabled = resume_config.get("enabled", False)
    resume_path = resume_config.get("checkpoint_path", None)

    if checkpointing_config.get("enabled", False) and resume_enabled and resume_path:

        # Determine if checkpoint is from wandb or local
        if resume_path.startswith(("wandb:", "wandb/")):
            # Try to load from wandb
            try:
                api = wandb.Api()
                artifact = api.artifact(resume_path)
                artifact_dir = artifact.download()
                ckpt_file = os.path.join(artifact_dir, "model.ckpt")
                lit_model = LitWrapper.load_from_checkpoint(ckpt_file)
                print(f"Resuming from wandb checkpoint: {resume_path}")
            except Exception as e:
                print(f"Warning: Failed to load wandb checkpoint: {e}")
                ckpt_file = None
        else:
            # Try to load from local path
            try:
                if os.path.exists(resume_path):
                    ckpt_file = resume_path
                    lit_model = LitWrapper.load_from_checkpoint(ckpt_file)
                    print(f"Resuming from local checkpoint: {resume_path}")
                else:
                    print(f"Warning: Local checkpoint not found at {resume_path}")
            except Exception as e:
                print(f"Warning: Failed to load local checkpoint: {e}")
                ckpt_file = None

    # If no checkpoint loaded, initialize a new model
    if ckpt_file is None:
        lit_model = LitWrapper(
            model=model,
            optimizer=optimizer,
            train_config=experiment.phase_configs.train,
            validation_config=experiment.phase_configs.validation,
            # test_config=experiment.phase_configs.test,
            plot_fn=experiment.misc.plot_fn,
            plot_interval=experiment.misc.plot_interval,
            num_viz_batches=experiment.misc.num_plots,
        )

    # Logger and Callbacks
    logger = initialize_logger(experiment)
    callbacks = initialize_callbacks(experiment)

    # accelerator = (
    #     "cpu" if torch.backends.mps.is_available() else "auto"
    # )  # matrix inverse is not compatible with mps for some reason
    accelerator = "auto"

    # Configure trainer with common parameters
    trainer_config = {
        "logger": logger,
        "max_epochs": epochs,
        "limit_train_batches": train_data_gen.num_batches,
        "limit_val_batches": validation_data_gen.num_batches,
        "log_every_n_steps": (
            getattr(experiment.misc, "log_interval", 50) if not logger else None
        ),
        "devices": "auto",
        "accelerator": accelerator,
        "num_sanity_val_steps": 0,
        "check_val_every_n_epoch": (
            getattr(experiment.misc, "check_validation_every_n_epoch", 1)
        ),
        "gradient_clip_val": (getattr(experiment.misc, "gradient_clip_val", 0.5)),
        "callbacks": callbacks,
        "enable_progress_bar": (getattr(experiment.misc, "enable_progress_bar", True)),
        "enable_checkpointing": (
            checkpointing_config.get("enabled", False)
            and (
                checkpointing_config.get("local", False)
                or checkpointing_config.get("wandb_save", False)
            )
        ),
        "enable_model_summary": True,
    }

    # Initialize the trainer
    trainer = pl.Trainer(**trainer_config)

    # Log hardware information
    log_hardware_info(logger)
    
    # Log training configuration
    log_training_config(trainer, train_data_gen, validation_data_gen, epochs, logger)

    trainer.fit(
        model=lit_model,
        train_dataloaders=train_dataloader,
        val_dataloaders=validation_dataloader,
        ckpt_path=ckpt_file,
    )


if __name__ == "__main__":
    torch.set_float32_matmul_precision("high")
    main()

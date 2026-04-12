import torch
import wandb

from utils.experiment.lightning_wrapper import LitWrapper
from utils.experiment.setup import (
    create_dataloader,
    initialize_experiment,
)
from utils.experiment.utils import (
    evaluate_model,
    find_checkpoint_paths,
    log_results,
)


def main():
    """Main function for model evaluation."""
    # TODO: this only evals last checkpoints
    # TODO: Should I override the LitModel hyperparams

    try:
        # Initialize experiment (this will parse the --config and --wandb-run-path arguments)
        experiment = initialize_experiment()

        # Create test data loader
        test_loader = create_dataloader(
            generator=experiment.generators.test,
            num_workers=getattr(
                experiment.misc,
                "num_test_workers",
                getattr(experiment.misc, "num_eval_workers", 1),
            ),
        )

        # Find checkpoint paths (will raise RuntimeError if checkpoints are missing)
        wandb_run_id = getattr(experiment.misc, "wandb_run_id", None)
        checkpoint_paths = find_checkpoint_paths(experiment, wandb_run_id)

        # Initialize wandb run once for all evaluations (if wandb logging is enabled)
        wandb_run = None
        if getattr(experiment.misc, "wandb_logging_enabled", False):
            try:
                from utils.experiment.utils import init_wandb_run

                # Initialize a shared run for all evaluations
                wandb_run = init_wandb_run(experiment)
                if wandb_run:
                    print(
                        "Initialized shared wandb run for all evaluations: "
                        f"{wandb_run.name} (ID: {wandb_run.id})"
                    )
            except Exception as e:
                print(f"Error initializing shared wandb run: {e}")

        # Evaluate each checkpoint type
        for checkpoint_type, checkpoint_path in checkpoint_paths.items():
            print(f"\nEvaluating {checkpoint_type} checkpoint: {checkpoint_path}")

            # Load model from checkpoint
            model = LitWrapper.load_from_checkpoint(
                checkpoint_path,
                model=experiment.model,
                plot_fn=experiment.misc.plot_fn,
                num_viz_batches=experiment.misc.num_plots,
                test_config=experiment.phase_configs.test,
            )

            if model is None:
                print(
                    f"Failed to load {checkpoint_type} checkpoint. "
                    "Skipping evaluation."
                )
                continue

            # Evaluate model
            results = evaluate_model(model, test_loader, checkpoint_type, experiment)

            # Log results
            log_results(results, experiment, checkpoint_type, wandb_run)

            # Print summary of results
            print(f"\nResults for {checkpoint_type} checkpoint:")
            for metric, value in results["metrics"].items():
                print(f"  {metric}: {value}")

        # Finish the shared wandb run if it exists
        if wandb_run is not None:
            wandb.finish()
            print(f"Shared wandb run finished: {wandb_run.name} (ID: {wandb_run.id})")

        print("\nEvaluation complete!")

    except Exception as e:
        print(f"Evaluation failed with error: {e}")
        import traceback

        traceback.print_exc()


if __name__ == "__main__":
    torch.set_float32_matmul_precision("high")
    main()

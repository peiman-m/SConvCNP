import gpytorch

from .gp import GPGroundTruthPredictor


class LinearGroundTruthPredictor(GPGroundTruthPredictor):
    def __init__(
        self,
        prior_std: float,
        noise_std: float,
    ) -> None:
        kernel = gpytorch.kernels.LinearKernel()
        kernel.variance = prior_std**2
        likelihood = gpytorch.likelihoods.GaussianLikelihood()
        likelihood.noise = noise_std**2

        super().__init__(kernel, likelihood)

"""Exact ARD Matérn-3/2 GP training without an N x N x D gradient tensor.

The estimator preserves scikit-learn's constructor, fitting, target
normalization, prediction and serialization interfaces.  Only the analytic
log-marginal-likelihood gradient is replaced.  The supported kernel is exactly
``ConstantKernel * Matern(nu=1.5, ARD) + WhiteKernel``.  Unsupported gradient
requests fail explicitly rather than allocating scikit-learn's large tensor.

Storage is O(N**2 + N*D), irrespective of the number of ARD hyperparameters.
This remains an exact, dense GP: no samples, features or optimizer evaluations
are removed, and the O(N**3) factorization cost is unchanged.
"""

import numpy as np
from scipy.linalg import cholesky, cho_solve
from scipy.linalg.lapack import dpotri
from scipy.spatial.distance import pdist, squareform
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, Product, Sum, WhiteKernel


class LowMemoryGaussianProcessRegressor(GaussianProcessRegressor):
    """GaussianProcessRegressor with a bounded-memory exact ARD gradient.

    There is intentionally no custom ``__init__``: all estimator parameters,
    including ``alpha``, ``normalize_y``, optimizer and restart budgets, retain
    their native meanings and work with ``sklearn.base.clone``.
    """

    def log_marginal_likelihood(self, theta=None, eval_gradient=False, clone_kernel=True):
        if theta is None or not eval_gradient:
            return super().log_marginal_likelihood(
                theta, eval_gradient=eval_gradient, clone_kernel=clone_kernel)

        if clone_kernel:
            kernel = self.kernel_.clone_with_theta(theta)
        else:
            kernel = self.kernel_
            kernel.theta = theta

        supported = (
            type(kernel) is Sum
            and type(kernel.k1) is Product
            and type(kernel.k1.k1) is ConstantKernel
            and type(kernel.k1.k2) is Matern
            and kernel.k1.k2.nu == 1.5
            and type(kernel.k2) is WhiteKernel
        )
        if not supported:
            raise ValueError(
                'Low-memory exact GP gradient requires '
                'ConstantKernel * ARD Matern(nu=1.5) + WhiteKernel')

        constant, matern, white = kernel.k1.k1, kernel.k1.k2, kernel.k2
        x = np.asarray(self.X_train_, dtype=float)
        lengths = np.asarray(matern.length_scale, dtype=float).reshape(-1)
        if lengths.shape != (x.shape[1],):
            raise ValueError('Low-memory exact GP requires one ARD length scale per feature')
        amplitude, noise = float(constant.constant_value), float(white.noise_level)
        n = x.shape[0]

        # Work in translated, scaled coordinates. Translation does not change
        # any pairwise distance, and avoids subtracting large common offsets.
        z = x - np.mean(x, axis=0)
        z /= lengths
        radius = squareform(pdist(z, metric='euclidean'))
        radius *= np.sqrt(3.)
        decay = np.exp(-radius)
        radius += 1.
        radius *= decay
        radius *= amplitude
        signal = radius

        # Fortran order permits LAPACK to factor this one covariance allocation
        # in place. There is never an N x N x D kernel-gradient allocation.
        covariance = np.array(signal, order='F', copy=True)
        covariance.flat[::n + 1] += noise
        covariance.flat[::n + 1] += self.alpha
        try:
            lower = cholesky(covariance, lower=True, overwrite_a=True, check_finite=False)
        except np.linalg.LinAlgError:
            return -np.inf, np.zeros_like(theta)
        del covariance

        y = np.asarray(self.y_train_)
        if y.ndim == 1:
            y = y[:, np.newaxis]
        alpha = cho_solve((lower, True), y, check_finite=False)
        values = -.5 * np.einsum('ik,ik->k', y, alpha)
        values -= np.log(np.diag(lower)).sum()
        values -= n / 2. * np.log(2. * np.pi)
        likelihood = values.sum(axis=-1)

        # Invert the factored covariance in place; dpotri fills one triangle.
        # Mirroring individual rows avoids additional N x N index arrays.
        inverse, info = dpotri(lower, lower=True, overwrite_c=True)
        if info < 0:
            raise ValueError('Invalid LAPACK dpotri argument: ' + str(-info))
        if info > 0:
            return -np.inf, np.zeros_like(theta)
        del lower
        for row in range(n):
            inverse[row, row + 1:] = inverse[row + 1:, row]
        inverse *= -y.shape[1]
        block_rows = 128
        for start in range(0, n, block_rows):
            stop = min(start + block_rows, n)
            inverse[start:stop] += alpha[start:stop] @ alpha.T
        del alpha

        # B is sum_o(alpha_o alpha_o^T) - n_outputs K^-1. The derivative of
        # a log length scale j is 3*a*exp(-r)*(z_i,j-z_k,j)^2.
        pieces = []
        if not constant.hyperparameter_constant_value.fixed:
            pieces.append(np.array([.5 * np.einsum('ij,ij->', inverse, signal)]))
        noise_gradient = .5 * noise * np.trace(inverse)
        del signal, radius
        if not matern.hyperparameter_length_scale.fixed:
            inverse *= decay
            inverse *= 1.5 * amplitude
            gradients = np.zeros(x.shape[1])
            # Each difference buffer is at most 128 x N, even for ARD60.
            # Direct differences also avoid cancellation in quadratic forms.
            for axis in range(x.shape[1]):
                for start in range(0, n, block_rows):
                    stop = min(start + block_rows, n)
                    difference = z[start:stop, axis, None] - z[None, :, axis]
                    np.square(difference, out=difference)
                    gradients[axis] += np.einsum(
                        'ij,ij->', inverse[start:stop], difference)
            pieces.append(gradients)
        if not white.hyperparameter_noise_level.fixed:
            pieces.append(np.array([noise_gradient]))
        gradient = np.concatenate(pieces) if pieces else np.empty(0)
        return likelihood, gradient

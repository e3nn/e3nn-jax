import jax
import jax.numpy as jnp
import pytest

from e3nn_jax import SO3Signal


def test_integrate_ones():
    sig = SO3Signal.from_function(
        lambda R: 1.0,
        res_beta=40,
        res_alpha=39,
        res_theta=40,
        quadrature="gausslegendre",
    )
    integral = sig.integrate()
    assert jnp.isclose(integral, 1.0)


@pytest.mark.parametrize("x", [[0.0, 1.0, 2.0], [1.0, 2.0, 3.0], [2.0, 3.0, 4.0]])
def test_integrate_vector(x):
    x = jnp.array(x)
    sig = SO3Signal.from_function(
        lambda R: R @ x,
        res_beta=40,
        res_alpha=39,
        res_theta=40,
        quadrature="gausslegendre",
    )
    integral = sig.integrate()
    assert jnp.allclose(integral, 0.0, atol=1e-3)


def test_sampling(num_seeds: int = 10):
    sig = SO3Signal.from_function(
        lambda R: 1.0,
        res_beta=40,
        res_alpha=39,
        res_theta=40,
        quadrature="gausslegendre",
    )
    seeds = jax.random.split(jax.random.PRNGKey(0), num_seeds)
    Rs = jax.vmap(sig.sample)(seeds)
    assert Rs.shape == (num_seeds, 3, 3)

    # Check that the samples are orthogonal.
    for R in Rs:
        assert jnp.allclose(R @ R.T, jnp.eye(3), atol=1e-6)


def test_sampling_constant_signal_is_uniform(num_seeds: int = 10_000):
    sig = SO3Signal.from_function(
        lambda R: 1.0,
        res_beta=40,
        res_alpha=39,
        res_theta=100,
        quadrature="gausslegendre",
    )
    seeds = jax.random.split(jax.random.PRNGKey(0), num_seeds)
    Rs = jax.vmap(sig.sample)(seeds)

    # Uniform rotations send each axis in all directions equally, so their mean is zero.
    # The standard deviation of each entry is 1 / sqrt(3 * num_seeds) = 0.006.
    assert jnp.allclose(jnp.mean(Rs, axis=0), 0.0, atol=0.05)

    # The rotation angle has density (1 - cos(angle)) / pi on [0, pi],
    # so a fraction 1/2 - 1/pi = 0.18 of the angles is below 90 degrees.
    # The standard deviation of this fraction is 0.004.
    cos_angle = (jnp.trace(Rs, axis1=1, axis2=2) - 1) / 2
    assert jnp.isclose(jnp.mean(cos_angle > 0), 1 / 2 - 1 / jnp.pi, atol=0.03)


def test_multiplication_scalar():
    sig1 = SO3Signal.from_function(
        lambda R: jnp.trace(R @ R),
        res_beta=40,
        res_alpha=39,
        res_theta=40,
        quadrature="gausslegendre",
    )
    integral1 = sig1.integrate()
    sig2 = sig1 * 2.7
    integral2 = sig2.integrate()
    assert jnp.isclose(integral2, 2.7 * integral1)


def test_multiplication_signal():
    sig1 = SO3Signal.from_function(
        lambda R: jnp.trace(R @ R),
        res_beta=40,
        res_alpha=39,
        res_theta=40,
        quadrature="gausslegendre",
    )
    integral1 = sig1.integrate()

    ones = SO3Signal.from_function(
        lambda R: 1.0,
        res_beta=40,
        res_alpha=39,
        res_theta=40,
        quadrature="gausslegendre",
    )
    sig2 = sig1 * ones
    integral2 = sig2.integrate()
    assert jnp.isclose(integral2, integral1)


def test_division_scalar():
    sig1 = SO3Signal.from_function(
        lambda R: jnp.trace(R @ R),
        res_beta=40,
        res_alpha=39,
        res_theta=40,
        quadrature="gausslegendre",
    )
    integral1 = sig1.integrate()
    sig2 = sig1 / 2.7
    integral2 = sig2.integrate()
    assert jnp.isclose(integral2, integral1 / 2.7)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_argmax(seed: int):
    rng = jax.random.PRNGKey(seed)
    F = jax.random.normal(rng, (3, 3))

    func = lambda R: jnp.exp(jnp.trace(F.T @ R))
    sig = SO3Signal.from_function(
        func,
        res_beta=50,
        res_alpha=50,
        res_theta=50,
        quadrature="gausslegendre",
    )

    U, S, VT = jnp.linalg.svd(F)
    R_argmax_expected = (
        U @ jnp.diag(jnp.asarray([1.0, 1.0, jnp.linalg.det(U @ VT)])) @ VT
    )
    R_argmax, _ = sig.argmax()

    assert jnp.allclose(func(R_argmax), func(R_argmax_expected), rtol=1e-2)


def test_apply():
    sig = SO3Signal.from_function(
        lambda R: jnp.trace(R @ R),
        res_beta=40,
        res_alpha=39,
        res_theta=40,
        quadrature="gausslegendre",
    )
    sig_applied = sig.apply(jnp.exp)
    sig_expected = SO3Signal.from_function(
        lambda R: jnp.exp(jnp.trace(R @ R)),
        res_beta=40,
        res_alpha=39,
        res_theta=40,
        quadrature="gausslegendre",
    )
    assert jnp.allclose(sig_applied.grid_values, sig_expected.grid_values)

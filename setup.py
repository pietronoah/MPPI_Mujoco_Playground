from setuptools import setup, find_packages

setup(
    name="mppi",
    packages=find_packages(include=["mppi"]),
    install_requires=[
        "numpy<2.0.0",
        "matplotlib",
        "tqdm",
        "tyro",
        "jax[cuda12]",
        "jax-cosmo",
        "mujoco",
        "brax",
        "art",
        "emoji",
        "scienceplots",
    ],
    package_data={"mppi": ["models/", "examples/"]},
    entry_points={
        "console_scripts": [
            "mppi=mppi.core.mppi_core:main",
        ],
    },
)

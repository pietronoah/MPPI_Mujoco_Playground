from dataclasses import dataclass

@dataclass
class MPPIConfig:
    # exp
    seed: int = 0
    output_dir: str = "output"
    n_steps: int = 100
    # env
    env_name: str = "mppi_default"
    backend: str = "positional"
    # diffusion
    Nsample: int = 2048  # number of samples
    Hsample: int = 16  # horizon of samples
    Hnode: int = 4  # node number for control
    Ndiffuse: int = 2  # number of diffusion steps
    Ndiffuse_init: int = 10  # number of diffusion steps for initial diffusion
    temp_sample: float = 0.06  # temperature for sampling
    # factor to scale the sigma of horizon diffuse
    horizon_diffuse_factor: float = 0.9
    traj_diffuse_factor: float = 0.5  # factor to scale the sigma of trajectory diffuse
    update_method: str = "mppi"  # update method
    sigma_scale: float = 1.0  # factor to scale the sigma of control
    discount_factor: float = 0.99  # discount factor for rewards

    n_episodes: int = 100  # number of episodes for dataset generation
    dataset_path: str = "offline_datasets/cheetah_mppi.npy"  # path to save the dataset
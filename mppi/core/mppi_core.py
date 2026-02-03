import os

os.environ['MUJOCO_GL'] = 'egl'
os.environ['PYOPENGL_PLATFORM'] = 'egl'

import time
import importlib
import sys
from dataclasses import dataclass
import functools
import argparse
import yaml
from tqdm import tqdm
import matplotlib.pyplot as plt
import scienceplots
import warnings

import mediapy as media

import jax
from jax import numpy as jnp
from jax_cosmo.scipy.interpolate import InterpolatedUnivariateSpline

#########################################
# MAIN MPPI SCRIPT
#########################################

# Ignore warnings
warnings.filterwarnings("ignore")
plt.style.use("science")

# XLA Triton GEMM for faster GPU steps
xla_flags = os.environ.get("XLA_FLAGS", "")
xla_flags += " --xla_gpu_triton_gemm_any=True"
os.environ["XLA_FLAGS"] = xla_flags
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

# MuJoCo Playground
from mujoco_playground._src.manipulation.franka_emika_panda.pick import PandaPickCube

# MPPI imports
from mppi.utils.io_utils import get_example_path, load_dataclass_from_dict
from mppi.examples import examples
from mppi.core.mppi_config import MPPIConfig

from mujoco_playground._src.mjx_env import render_array

plt.style.use("science")

xla_flags = os.environ.get("XLA_FLAGS", "")
xla_flags += " --xla_gpu_triton_gemm_any=True"
os.environ["XLA_FLAGS"] = xla_flags

def rollout_us(step_env, state, us):
    def step(s, u):
        s = step_env(s, u)
        return s, (s.reward, s.obs)

    _, (rews, obs_traj) = jax.lax.scan(step, state, us)
    return rews, obs_traj

@jax.jit
def softmax_update(weights, U0s, sigma, mu_0t):
    mu_0tm1 = jnp.einsum("n,nij->ij", weights, U0s)
    return mu_0tm1, sigma


class MBDPI:
    def __init__(self, args: MPPIConfig, env):
        self.args = args
        self.env = env
        self.nu = env.action_size

        self.update_fn = {
            "mppi": softmax_update,
        }[args.update_method]

        sigma0 = 1e-2
        sigma1 = 1.0
        sigma_scale = args.sigma_scale
        A = sigma0
        B = jnp.log(sigma1 / sigma0) / args.Ndiffuse
        self.sigma_control = (
            args.horizon_diffuse_factor ** jnp.arange(args.Hnode + 1)[::-1]
        )

        self.sigma_control *= sigma_scale
        # print(self.sigma_control)

        # node to u
        self.ctrl_dt = 0.02
        self.step_us = jnp.linspace(0, self.ctrl_dt * args.Hsample, args.Hsample + 1)
        self.step_nodes = jnp.linspace(0, self.ctrl_dt * args.Hsample, args.Hnode + 1)
        self.node_dt = self.ctrl_dt * (args.Hsample) / (args.Hnode)

        # setup function
        self.rollout_us = jax.jit(functools.partial(rollout_us, self.env.step))
        self.rollout_us_vmap = jax.jit(jax.vmap(self.rollout_us, in_axes=(None, 0)))
        self.node2u_vmap = jax.jit(jax.vmap(self.node2u, in_axes=(1), out_axes=(1))) 
        self.u2node_vmap = jax.jit(jax.vmap(self.u2node, in_axes=(1), out_axes=(1)))
        self.node2u_vvmap = jax.jit(jax.vmap(self.node2u_vmap, in_axes=(0))) 
        self.u2node_vvmap = jax.jit(jax.vmap(self.u2node_vmap, in_axes=(0)))

    @functools.partial(jax.jit, static_argnums=(0,))
    def node2u(self, nodes):
        spline = InterpolatedUnivariateSpline(self.step_nodes, nodes, k=2)
        us = spline(self.step_us)
        return us

    @functools.partial(jax.jit, static_argnums=(0,))
    def u2node(self, us):
        spline = InterpolatedUnivariateSpline(self.step_us, us, k=2)
        nodes = spline(self.step_nodes)
        return nodes

    @functools.partial(jax.jit, static_argnums=(0,))
    def reverse_once(self, state, rng, Ybar_i, noise_scale):
        # sample from q_i
        rng, Y0s_rng = jax.random.split(rng)
        eps_Y = jax.random.normal(
            Y0s_rng, (self.args.Nsample, self.args.Hnode + 1, self.nu)
        )
        Y0s = eps_Y * noise_scale[None, :, None] + Ybar_i
        Y0s = jnp.clip(Y0s, -1.0, 1.0)
        us = self.node2u_vvmap(Y0s)

        rewss, pipeline_statess = self.rollout_us_vmap(state, us)
        rew_Ybar_i = rewss[-1].mean()
        rews = rewss.mean(axis=-1)
        logp0 = (rews - rew_Ybar_i) / rews.std(axis=-1) / self.args.temp_sample

        weights = jax.nn.softmax(logp0)
        Ybar, new_noise_scale = self.update_fn(weights, Y0s, noise_scale, Ybar_i)

        # NOTE: update only with reward
        Ybar = jnp.einsum("n,nij->ij", weights, Y0s)

        info = {
            "rews": rews,
            "new_noise_scale": new_noise_scale,
        }

        return rng, Ybar, info

    def reverse(self, state, YN, rng):
        Yi = YN
        with tqdm(range(self.args.Ndiffuse - 1, 0, -1), desc="Diffusing") as pbar:
            for i in pbar:
                t0 = time.time()
                rng, Yi, rews = self.reverse_once(
                    state, rng, Yi, self.sigmas[i] * jnp.ones(self.args.Hnode + 1)
                )
                Yi.block_until_ready()
                freq = 1 / (time.time() - t0)
                pbar.set_postfix({"rew": f"{rews.mean():.2e}", "freq": f"{freq:.2f}"})
        return Yi

    @functools.partial(jax.jit, static_argnums=(0,))
    def shift(self, Y):
        u = self.node2u_vmap(Y)
        u = jnp.roll(u, -1, axis=0)
        u = u.at[-1].set(jnp.zeros(self.nu))
        Y = self.u2node_vmap(u)
        return Y

    def shift_Y_from_u(self, u, n_step):
        u = jnp.roll(u, -n_step, axis=0)
        u = u.at[-n_step:].set(jnp.zeros_like(u[-n_step:]))
        Y = self.u2node_vmap(u)
        return Y


def main():

    def reverse_scan(rng_Y0_state, factor):
        rng, Y0, state = rng_Y0_state
        rng, Y0, info = mbdpi.reverse_once(state, rng, Y0, factor)
        return (rng, Y0, state), info
    
    parser = argparse.ArgumentParser()
    config_or_example = parser.add_mutually_exclusive_group(required=True)
    config_or_example.add_argument("--config", type=str, default=None)
    config_or_example.add_argument("--example", type=str, default=None)
    config_or_example.add_argument("--list-examples", action="store_true")
    parser.add_argument("--custom-env", type=str, default=None)
    args = parser.parse_args()

    if args.list_examples:
        print("Examples:")
        for example in examples:
            print(f"  {example}")
        return

    if args.custom_env:
        sys.path.append(os.getcwd())
        importlib.import_module(args.custom_env)

    if args.example:
        config_dict = yaml.safe_load(open(get_example_path(args.example + ".yaml")))
    else:
        config_dict = yaml.safe_load(open(args.config))

    mppi_config = load_dataclass_from_dict(MPPIConfig, config_dict)
    rng = jax.random.PRNGKey(seed=mppi_config.seed)

    # Create MuJoCo environment
    rng, rng_reset = jax.random.split(rng)
    env = PandaPickCube()
    env.mj_model.vis.global_.offwidth = 1920
    env.mj_model.vis.global_.offheight = 1080

    step_env = jax.jit(env.step)
    state = env.reset(rng_reset)

    mbdpi = MBDPI(mppi_config, env)

    YN = jnp.zeros([mppi_config.Hnode + 1, mbdpi.nu])
    Y0 = YN

    Nstep = mppi_config.n_steps
    rews = []
    rollout = []
    us = []
    infos = []
    rews_plan = []

    rollout_states = []

    env.active_camera = "side"

    with tqdm(range(Nstep), desc="Rollout") as pbar:
        for t in pbar:
            state = step_env(state, Y0[0])
            rollout_states.append(state)
            rews.append(state.reward)
            us.append(Y0[0])

            Y0 = mbdpi.shift(Y0)

            n_diffuse = mppi_config.Ndiffuse
            if t == 0:
                n_diffuse = mppi_config.Ndiffuse_init
                
            t0 = time.time()
            traj_diffuse_factors = (
                mbdpi.sigma_control * mppi_config.traj_diffuse_factor ** (jnp.arange(n_diffuse))[:, None]
            )

            (rng, Y0, _), info = jax.lax.scan(
                reverse_scan, (rng, Y0, state), traj_diffuse_factors
            )

            rews_plan.append(info["rews"][-1].mean())
            infos.append(info)
            freq = 1 / (time.time() - t0)
            pbar.set_postfix({"rew": f"{state.reward:.2e}", "freq": f"{freq:.2f}"})
        # Optionally render
        frames = render_array(
            env.mj_model,
            rollout_states,
            height=1080,
            width=1920
        )
        save_path = "franka_pick_cube.mp4"
        media.write_video(save_path, frames, fps=50)
        print(f"Video saved at: {save_path}")

    print(f"Mean reward: {jnp.array(rews).mean():.2e}")


if __name__ == "__main__":
    main()

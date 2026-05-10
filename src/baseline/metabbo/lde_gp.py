"""
Genetic programming (DEAP) replacement for the LSTM policy in LDE.

The neural controller in LDE maps population features to scale factors and
crossover rates. Here, typed GP trees map the same four numpy feature blocks
(normalized fitness, current histogram, past histogram mean, auxiliary
template) into a length ``2 * NP`` control vector, which is squashed to ``(0, 1)``
like the original clipped Normal samples.

The outer training loop calls ``eaSimple`` with ``ngen=1`` each
``train_episode``, analogous to one policy-gradient update in ``LDE``.
"""

from __future__ import annotations

import os
from typing import List, Optional, Union, Literal, Mapping, Any

import numpy as np
import torch
from deap import algorithms, base, creator, gp, tools

from ...environment.parallelenv.parallelenv import ParallelEnv
from ...rl.basic_agent import Basic_Agent
from ...rl.utils import save_class


def _lde_gp_join_agent_save_dir(agent_save_dir: str, agent_name: str, train_name: str) -> str:
    """Same checkpoint subdirectory layout as ``LDE`` (kept local so ``lde.py`` stays unchanged)."""
    return os.path.join(agent_save_dir, agent_name, train_name)


def _lde_gp_parallel_env_devices(config, compute_resource: Mapping[str, Any] | None):
    """Match ``LDE.train_episode`` defaults for ``ParallelEnv`` CPU/GPU allocation."""
    num_cpus = None
    num_gpus = 0 if config.device == "cpu" else torch.cuda.device_count()
    if compute_resource:
        if "num_cpus" in compute_resource:
            num_cpus = compute_resource["num_cpus"]
        if "num_gpus" in compute_resource:
            num_gpus = compute_resource["num_gpus"]
    return num_cpus, num_gpus


def _lde_gp_rollout_results_dict(env, return_sum: float, config, required_info: Mapping[str, str] | None):
    """Same rollout dict shape as ``LDE.rollout_episode`` (local copy; ``lde.py`` not modified)."""
    if required_info is None:
        required_info = {}
    env_cost = env.get_env_attr("cost")
    env_fes = env.get_env_attr("fes")
    results = {"cost": env_cost, "fes": env_fes, "return": return_sum}
    if getattr(config, "full_meta_data", False):
        meta_X = env.get_env_attr("meta_X")
        meta_Cost = env.get_env_attr("meta_Cost")
        results["metadata"] = {"X": meta_X, "Cost": meta_Cost}
    for key in required_info.keys():
        results[key] = getattr(env, required_info[key])
    return results


def _bins_to_np(h: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Interpolate a short histogram vector to the length of ``ref`` (NP)."""
    if h.size == 0 or ref.size == 0:
        return np.zeros_like(ref)
    xi = np.linspace(0.0, 1.0, ref.shape[0], dtype=np.float64)
    xh = np.linspace(0.0, 1.0, h.shape[0], dtype=np.float64)
    return np.interp(xi, xh, h.astype(np.float64))


def _concat_action(f: np.ndarray, cr: np.ndarray) -> np.ndarray:
    """Concatenate F and CR parts of length NP into one ``2*NP`` vector."""
    f = np.asarray(f, dtype=np.float64).ravel()
    cr = np.asarray(cr, dtype=np.float64).ravel()
    return np.concatenate([f, cr])

#  norm
def _norm(a: np.ndarray) -> np.ndarray:
    """Normalize a vector by its maximum absolute value."""
    a = np.asarray(a, dtype=np.float64).ravel()
    if a.size == 0:
        return a

    scale = float(np.max(np.abs(a)))
    if scale < 1e-8:
        return np.zeros_like(a)

    return a / scale

# center
#def _center(a: np.ndarray) -> np.ndarray:
    """Mean-center a vector: use relative deviation from its own mean."""
    a = np.asarray(a, dtype=np.float64).ravel()
    if a.size == 0:
        return a
    return a - float(np.mean(a))

def _register_lde_gp_deap_types():
    if not hasattr(creator, "FitnessMinLDE_GP"):
        creator.create("FitnessMinLDE_GP", base.Fitness, weights=(-1.0,))
    if not hasattr(creator, "IndividualLDE_GP"):
        creator.create("IndividualLDE_GP", gp.PrimitiveTree, fitness=creator.FitnessMinLDE_GP)


class _RandnEphemeral:
    """Pickle-safe ephemeral generator for DEAP (``lambda`` closures break ``pickle.dump``)."""

    __slots__ = ("n",)

    def __init__(self, n: int):
        self.n = int(n)

    def __call__(self) -> np.ndarray:
        return np.random.randn(self.n).astype(np.float64)


def _evaluate_stub(_individual):
    """Placeholder registered on the toolbox between checkpoints (pickle-safe)."""
    return (1e12,)


def build_lde_gp_primitive_set(np_: int, bins: int) -> gp.PrimitiveSetTyped:
    """
    Typed primitive set with four ndarray inputs (same layout as ``LDE_Optimizer.__get_feature``).

    - ``fit``: normalized fitness per rank, shape ``(NP,)``
    - ``hist``: bin counts of current fitness histogram, shape ``(BINS,)``
    - ``past``: mean past histogram, shape ``(BINS,)``
    - ``aux``: auxiliary template of shape ``(NP,)`` (runtime: linspace template)
    """
    pset = gp.PrimitiveSetTyped("MAIN", [np.ndarray, np.ndarray, np.ndarray, np.ndarray], np.ndarray)
    pset.renameArguments(ARG0="fit", ARG1="hist", ARG2="past", ARG3="aux")

    pset.addPrimitive(np.add, [np.ndarray, np.ndarray], np.ndarray)
    pset.addPrimitive(np.subtract, [np.ndarray, np.ndarray], np.ndarray)
    pset.addPrimitive(np.multiply, [np.ndarray, np.ndarray], np.ndarray)
    pset.addPrimitive(_bins_to_np, [np.ndarray, np.ndarray], np.ndarray)
    pset.addPrimitive(_concat_action, [np.ndarray, np.ndarray], np.ndarray)
    #pset.addPrimitive(np.tanh, [np.ndarray], np.ndarray)
    #pset.addPrimitive(_center, [np.ndarray], np.ndarray)
    pset.addPrimitive(_norm, [np.ndarray], np.ndarray)
    pset.addPrimitive(np.abs, [np.ndarray], np.ndarray)

    pset.addEphemeralConstant("randN", _RandnEphemeral(np_), np.ndarray)
    return pset


class LDE_GP(Basic_Agent):
    """
    LDE backbone (``LDE_Optimizer``) with a DEAP genetic-programming policy instead of ``PolicyNet``.

    Configure optional attributes on ``config``:

    - ``gp_pop_size`` (default 24): GP population size per generation.
    - ``gp_cxpb`` (default 0.9), ``gp_mutpb`` (default 0.15): variation probabilities.
    - ``gp_tree_min``, ``gp_tree_max`` (default 1, 3): half-and-half tree depth.
    """

    def __init__(self, config):
        super().__init__(config)
        self.config = config
        self.config.NP = getattr(self.config, "NP", 50)
        self.config.BINS = getattr(self.config, "BINS", 5)
        self.config.node_dim = self.config.NP + 2 * self.config.BINS

        self.gp_pop_size = int(getattr(self.config, "gp_pop_size", 24))
        self.gp_cxpb = float(getattr(self.config, "gp_cxpb", 0.9))
        self.gp_mutpb = float(getattr(self.config, "gp_mutpb", 0.15))
        self.gp_tree_min = int(getattr(self.config, "gp_tree_min", 1))
        self.gp_tree_max = int(getattr(self.config, "gp_tree_max", 3))

        self.config.agent_save_dir = _lde_gp_join_agent_save_dir(
            self.config.agent_save_dir, self.__str__(), self.config.train_name
        )

        _register_lde_gp_deap_types()
        self._pset = build_lde_gp_primitive_set(self.config.NP, self.config.BINS)
        self._toolbox = base.Toolbox()
        self._toolbox.register("expr", gp.genHalfAndHalf, pset=self._pset, min_=self.gp_tree_min, max_=self.gp_tree_max)
        self._toolbox.register("individual", tools.initIterate, creator.IndividualLDE_GP, self._toolbox.expr)
        self._toolbox.register("population", tools.initRepeat, list, self._toolbox.individual)
        self._toolbox.register("compile", gp.compile, pset=self._pset)
        self._toolbox.register("select", tools.selTournament, tournsize=3)
        self._toolbox.register("mate", gp.cxOnePoint)
        self._toolbox.register(
            "expr_mut", gp.genHalfAndHalf, pset=self._pset, min_=0, max_=2
        )
        self._toolbox.register("mutate", gp.mutUniform, expr=self._toolbox.expr_mut, pset=self._pset)
        self._toolbox.register("evaluate", _evaluate_stub)

        self._toolbox.decorate(
            "mate",
            gp.staticLimit(key=len, max_value=40),
        )
        self._toolbox.decorate(
            "mutate",
            gp.staticLimit(key=len, max_value=40),
        )

        self._gp_pop: Optional[List] = None
        self._hof = tools.HallOfFame(1)
        self._stats = tools.Statistics(lambda ind: ind.fitness.values[0])
        self._stats.register("avg", np.mean)
        self._stats.register("min", np.min)
        self._stats.register("max", np.max)

        self.learning_time = 0
        self.cur_checkpoint = 0
        save_class(self.config.agent_save_dir, "checkpoint-" + str(self.cur_checkpoint), self)
        self.cur_checkpoint += 1

    def __str__(self):
        return "LDE_GP"

    def get_step(self):
        return self.learning_time

    def _state_blocks(self, row: np.ndarray):
        n = self.config.NP
        b = self.config.BINS
        fit = row[:n].astype(np.float64, copy=False)
        hist = row[n : n + b].astype(np.float64, copy=False)
        past = row[n + b : n + 2 * b].astype(np.float64, copy=False)
        aux = np.linspace(0.0, 1.0, n, dtype=np.float64)
        return fit, hist, past, aux

    def _vector_from_tree(self, individual, fit, hist, past, aux) -> np.ndarray:
        func = self._toolbox.compile(expr=individual)
        try:
            raw = func(fit, hist, past, aux)
            raw = np.asarray(raw, dtype=np.float64).ravel()
        except Exception:
            raw = np.zeros(2 * self.config.NP, dtype=np.float64)

        target = 2 * self.config.NP
        if raw.size == 0:
            raw = np.zeros(target, dtype=np.float64)
        elif raw.size < target:
            raw = np.pad(raw, (0, target - raw.size), mode="constant", constant_values=0.0)
        else:
            raw = raw[:target]
        z = np.clip(raw, -10.0, 10.0)
        return 1.0 / (1.0 + np.exp(-z))

    def _actions_from_gp(self, individual, input_net: np.ndarray) -> np.ndarray:
        """Build batch actions shaped ``(batch_size, 1, 2*NP)`` for ``ParallelEnv``."""
        if input_net.ndim == 1:
            input_net = input_net[None, :]
        batch = []
        for b in range(input_net.shape[0]):
            fit, hist, past, aux = self._state_blocks(input_net[b])
            vec = self._vector_from_tree(individual, fit, hist, past, aux)
            batch.append(vec.reshape(1, -1))
        return np.stack(batch, axis=0)

    def _rollout_mean_gbest(self, individual, envs, seeds, para_mode, compute_resource) -> float:
        num_cpus, num_gpus = _lde_gp_parallel_env_devices(self.config, compute_resource or {})
        env = ParallelEnv(envs, para_mode, num_cpus=num_cpus, num_gpus=num_gpus)
        env.seed(seeds)
        input_net = env.reset()
        while not env.all_done():
            action = self._actions_from_gp(individual, input_net)
            input_net, _, _, _ = env.step(action)
        gbest = env.get_env_attr("gbest_cost")
        env.close()
        return float(np.mean(np.asarray(gbest, dtype=np.float64)))

    def train_episode(
        self,
        envs,
        seeds: Optional[Union[int, List[int], np.ndarray]],
        para_mode: Literal["dummy", "subproc", "ray", "ray-subproc"] = "dummy",
        compute_resource=None,
        tb_logger=None,
        required_info=None,
    ):
        if compute_resource is None:
            compute_resource = {}
        if required_info is None:
            required_info = {}

        def evaluate_candidate(individual):
            return (self._rollout_mean_gbest(individual, envs, seeds, para_mode, compute_resource),)

        self._toolbox.unregister("evaluate")
        self._toolbox.register("evaluate", evaluate_candidate)

        if self._gp_pop is None:
            self._gp_pop = self._toolbox.population(n=self.gp_pop_size)

        self._gp_pop, _ = algorithms.eaSimple(
            self._gp_pop,
            self._toolbox,
            cxpb=self.gp_cxpb,
            mutpb=self.gp_mutpb,
            ngen=1,
            stats=self._stats,
            halloffame=self._hof,
            verbose=False,
        )

        self.learning_time += 1

        if self.learning_time >= (self.config.save_interval * self.cur_checkpoint) and getattr(
            self.config, "end_mode", "step"
        ) == "step":
            self._toolbox.unregister("evaluate")
            self._toolbox.register("evaluate", _evaluate_stub)
            save_class(self.config.agent_save_dir, "checkpoint-" + str(self.cur_checkpoint), self)
            self.cur_checkpoint += 1

        is_train_ended = self.learning_time >= self.config.max_learning_step

        hof_best_cost = self._hof[0].fitness.values[0] if len(self._hof) > 0 else float("nan")
        pop_costs = [ind.fitness.values[0] for ind in self._gp_pop]
        current_best_cost = float(np.min(pop_costs)) if pop_costs else float("nan")
        mean_pop = float(np.mean(pop_costs)) if pop_costs else float("nan")

        if not getattr(self.config, "no_tb", False) and tb_logger is not None:
            tb_logger.add_scalar("gp/current_best_mean_gbest", current_best_cost, self.learning_time)
            tb_logger.add_scalar("gp/pop_mean_gbest", mean_pop, self.learning_time)
            tb_logger.add_scalar("gp/hof_best_mean_gbest", hof_best_cost, self.learning_time)

        return_info = {
            "return": [-current_best_cost] * len(envs),
            "loss": [mean_pop],
            "learn_steps": self.learning_time,
            "gbest": np.full(len(envs), current_best_cost, dtype=np.float64),
            "gp_current_best_mean_gbest": [current_best_cost],
            "gp_pop_mean_gbest": [mean_pop],
            "gp_hof_best_mean_gbest": [hof_best_cost],
        }

        if required_info:
            num_cpus, num_gpus = _lde_gp_parallel_env_devices(self.config, compute_resource)
            pe = ParallelEnv(envs, para_mode, num_cpus=num_cpus, num_gpus=num_gpus)
            pe.seed(seeds)
            obs = pe.reset()
            while not pe.all_done():
                act = self._actions_from_gp(self._hof[0], obs)
                obs, _, _, _ = pe.step(act)
            for key, attr in required_info.items():
                return_info[key] = pe.get_env_attr(attr)
            pe.close()
            if "cost" in return_info:
                try:
                    env_cost = np.asarray(return_info["cost"])
                    if env_cost.ndim == 2 and env_cost.shape[0] == len(envs):
                        return_info["gbest"] = env_cost[:, -1]
                except Exception:
                    pass

        return is_train_ended, return_info

    def rollout_episode(self, env, seed=None, required_info=None):
        if required_info is None:
            required_info = {}
        if len(self._hof) == 0:
            raise RuntimeError("Hall of Fame is empty; train at least one generation before rollout.")

        if seed is not None:
            env.seed(seed)
        input_net = env.reset()
        r_acc = 0.0
        is_done = False
        while not is_done:
            action = self._actions_from_gp(self._hof[0], input_net)
            if action.ndim == 3:
                action = action[:, 0, :]
            input_net, reward, is_done, _ = env.step(action)
            r_acc += float(np.mean(np.asarray(reward, dtype=np.float64)))

        return _lde_gp_rollout_results_dict(env, r_acc, self.config, required_info)

"""
Shared import/bootstrap for minimal MetaBBO examples.

MetaBox modules under ``src/`` use relative imports like ``...environment`` that
resolve only when loaded as ``metaevobox.baseline.metabbo.<module>``. Importing
``baseline`` as a flat top-level package breaks; we register namespace parents
and exec the metabbo file directly.

Also stubs ``save_class`` in ``metaevobox.rl.utils`` before loading agents so
demo scripts skip checkpoint pickling (optional for LDE; avoids GP toolbox issues).

Stock ``LDE.train_episode`` does ``env.get_env_attr("cost")[:, -1]``, but
``ParallelEnv.get_env_attr`` returns a list of per-env curves. The examples-only
subclass returned by ``load_lde_class()`` temporarily normalizes ``cost`` to a
2-D ``ndarray`` so **no changes under ``src/``** are required for these demos.

Runners also share ``ensure_examples_on_path``, ``minimal_prepare_config``,
``minimal_first_problem``, ``minimal_run_train_episodes``, ``minimal_rollout``,
and ``minimal_head_to_head_rows`` to keep benchmark scripts thin.
"""

from __future__ import annotations

import copy
import importlib.util
import sys
import types
from contextlib import contextmanager
from pathlib import Path
from typing import Any, List, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
EXAMPLES_DIR = Path(__file__).resolve().parent


def setup_src_path() -> None:
    if str(SRC) not in sys.path:
        sys.path.insert(0, str(SRC))


def ensure_examples_on_path() -> None:
    """So ``from minimal_metabox_env import ...`` works when running ``python examples/....py``."""
    if str(EXAMPLES_DIR) not in sys.path:
        sys.path.insert(0, str(EXAMPLES_DIR))


def minimal_prepare_config(
    user: dict,
    *,
    train_name: str = "minimal_example",
    max_fes: int = 800,
) -> Tuple[Any, Any, Any]:
    """
    Build ``Config`` (with argv sanitized), ``construct_problem_set``, return
    ``(cfg, train_set, test_set)``. Call ``setup_src_path()`` first.
    """
    from config import Config
    from environment.problem.utils import construct_problem_set

    argv = sys.argv[:]
    sys.argv = [argv[0]]
    try:
        cfg = Config(user)
    finally:
        sys.argv = argv
    cfg.train_name = train_name
    cfg.maxFEs = max_fes
    cfg, (train_set, test_set) = construct_problem_set(cfg)
    return cfg, train_set, test_set


def minimal_first_problem(train_set, *, batch_size: int = 1):
    """First problem instance after shuffle (typical batch size 1 for demos)."""
    train_set.batch_size = batch_size
    train_set.shuffle()
    return train_set[0][0]


def _default_lde_optimizer_cls():
    """Legacy fallback for existing LDE scripts. New MetaBBO scripts should pass optimizer_cls explicitly."""
    from environment.optimizer import LDE_Optimizer

    return LDE_Optimizer


def minimal_env_list(cfg, problem, optimizer_cls=None):
    from environment.basic_environment import PBO_Env

    if optimizer_cls is None:
        optimizer_cls = _default_lde_optimizer_cls()

    return [
        PBO_Env(copy.deepcopy(problem), optimizer_cls(copy.deepcopy(cfg)))
        for _ in range(cfg.train_batch_size)
    ]


def minimal_run_train_episodes(
    agent,
    cfg,
    problem,
    optimizer_cls=None,
    *,
    n_steps: int = 2,
    seed_base: int = 10_000,
    para_mode: str = "dummy",
) -> List[Tuple[bool, dict]]:
    """Run ``n_steps`` ``train_episode`` calls; return ``[(done, return_info), ...]``."""
    out: List[Tuple[bool, dict]] = []
    for step in range(n_steps):
        envs = minimal_env_list(cfg, problem, optimizer_cls)
        seeds = [seed_base + step * 100 + i for i in range(len(envs))]
        done, info = agent.train_episode(
            envs=envs,
            seeds=seeds,
            para_mode=para_mode,
            compute_resource={},
            tb_logger=None,
            required_info={},
        )
        out.append((done, info))
    return out


def minimal_rollout(agent, cfg, problem, optimizer_cls=None, *, seed: int = 42, required_info=None):
    if required_info is None:
        required_info = {}
    from environment.basic_environment import PBO_Env

    if optimizer_cls is None:
        optimizer_cls = _default_lde_optimizer_cls()

    env = PBO_Env(copy.deepcopy(problem), optimizer_cls(copy.deepcopy(cfg)))
    return agent.rollout_episode(env, seed=seed, required_info=required_info)


def _cost_rows(cost: Any) -> List[np.ndarray]:
    """
    Convert rollout ``cost`` into a list of 1-D float arrays.

    Different env wrappers may return cost as:
    - a single 1-D curve,
    - a 2-D array of curves,
    - a list containing one or more curves,
    - or occasionally a scalar.

    This helper normalizes those cases so we can summarize rollout cost safely.
    """
    if cost is None:
        return []

    if isinstance(cost, (list, tuple)):
        try:
            arr = np.asarray(cost, dtype=np.float64)
            if arr.size > 0:
                if arr.ndim <= 1:
                    return [arr.ravel()]
                return [arr[i].ravel() for i in range(arr.shape[0]) if arr[i].size > 0]
        except Exception:
            pass

        rows: List[np.ndarray] = []
        for item in cost:
            try:
                arr = np.asarray(item, dtype=np.float64).ravel()
            except Exception:
                continue
            if arr.size > 0:
                rows.append(arr)
        return rows

    try:
        arr = np.asarray(cost, dtype=np.float64)
    except Exception:
        return []

    if arr.size == 0:
        return []

    if arr.ndim == 0:
        return [arr.reshape(1)]

    if arr.ndim == 1:
        return [arr.ravel()]

    return [arr[i].ravel() for i in range(arr.shape[0]) if arr[i].size > 0]


def rollout_cost_summary(cost: Any) -> Tuple[float, float]:
    """
    Return ``(rollout_final_cost, rollout_best_cost)``.

    - rollout_final_cost: mean of the final logged cost in each rollout curve.
    - rollout_best_cost: mean of the minimum logged cost in each rollout curve.

    For best-so-far cost curves, these two values are often the same or close.
    """
    rows = _cost_rows(cost)
    if not rows:
        return float("nan"), float("nan")

    final_vals = []
    best_vals = []
    for row in rows:
        row = row[np.isfinite(row)]
        if row.size == 0:
            continue
        final_vals.append(float(row[-1]))
        best_vals.append(float(np.min(row)))

    if not final_vals:
        return float("nan"), float("nan")

    return float(np.mean(final_vals)), float(np.mean(best_vals))


def rollout_best_so_far_curve(cost: Any) -> List[float]:
    """
    Return a 1-D best-so-far cost curve from a rollout ``cost`` object.

    ``LDE_Optimizer.cost`` is already intended to be best-so-far. This helper
    still applies a cumulative minimum so callers get a monotone curve even if a
    future optimizer returns raw logged costs. Rollouts here are normally
    single-env; if multiple curves appear, align to the shortest length and
    average them.
    """
    rows = _cost_rows(cost)
    curves: List[np.ndarray] = []
    for row in rows:
        row = row[np.isfinite(row)]
        if row.size == 0:
            continue
        curves.append(np.minimum.accumulate(row))

    if not curves:
        return []

    if len(curves) == 1:
        return [float(x) for x in curves[0]]

    min_len = min(len(curve) for curve in curves)
    if min_len <= 0:
        return []
    stacked = np.vstack([curve[:min_len] for curve in curves])
    return [float(x) for x in np.mean(stacked, axis=0)]


def minimal_head_to_head_rows(
    agent,
    cfg,
    problem,
    optimizer_cls=None,
    *,
    n_steps: int = 2,
    seed_base: int = 10_000,
    rollout_seed: int = 42,
) -> List[dict]:
    """Metrics rows for ``compare_lde_lde_gp``-style printing (includes one rollout row)."""
    rows: List[dict] = []

    for step, (done, info) in enumerate(
        minimal_run_train_episodes(
            agent,
            cfg,
            problem,
            optimizer_cls,
            n_steps=n_steps,
            seed_base=seed_base,
        )
    ):
        rows.append(
            {
                "step": step + 1,
                "learn_steps": info["learn_steps"],
                "loss": float(info["loss"][0]),
                "gbest_mean": float(info["gbest"].mean()),
                "done": bool(done),
            }
        )

    res = minimal_rollout(agent, cfg, problem, optimizer_cls, seed=rollout_seed)
    learn = getattr(agent, "learning_time", None)

    rollout_final_cost, rollout_best_cost = rollout_cost_summary(res.get("cost"))
    cost_curve = rollout_best_so_far_curve(res.get("cost"))

    rows.append(
        {
            "step": "rollout",
            "learn_steps": learn,
            "loss": float("nan"),
            "gbest_mean": float("nan"),
            "done": False,
            "rollout_final_cost": rollout_final_cost,
            "rollout_best_cost": rollout_best_cost,
            "cost_curve": cost_curve,
            "return": float(res["return"]),
            "fes": res["fes"],
        }
    )
    return rows


def _noop_save_class(*_a, **_k) -> None:
    return None


def ensure_metaevobox_namespaces() -> None:
    root = types.ModuleType("metaevobox")
    root.__path__ = [str(SRC)]
    sys.modules.setdefault("metaevobox", root)

    bl = types.ModuleType("metaevobox.baseline")
    bl.__path__ = [str(SRC / "baseline")]
    sys.modules.setdefault("metaevobox.baseline", bl)

    mbb = types.ModuleType("metaevobox.baseline.metabbo")
    mbb.__path__ = [str(SRC / "baseline" / "metabbo")]
    sys.modules.setdefault("metaevobox.baseline.metabbo", mbb)


def preload_rl_utils_stub_save() -> None:
    mrl = types.ModuleType("metaevobox.rl")
    mrl.__path__ = [str(SRC / "rl")]
    sys.modules.setdefault("metaevobox.rl", mrl)

    path = SRC / "rl" / "utils.py"
    spec = importlib.util.spec_from_file_location("metaevobox.rl.utils", path)
    mru = importlib.util.module_from_spec(spec)
    mru.__package__ = "metaevobox.rl"
    assert spec.loader is not None
    spec.loader.exec_module(mru)
    mru.save_class = _noop_save_class
    sys.modules["metaevobox.rl.utils"] = mru


def _exec_metabbo_file(filename: str, full_module_name: str):
    ensure_metaevobox_namespaces()
    preload_rl_utils_stub_save()
    path = SRC / "baseline" / "metabbo" / filename
    spec = importlib.util.spec_from_file_location(
        full_module_name,
        path,
        submodule_search_locations=[str(path.parent)],
    )
    mod = importlib.util.module_from_spec(spec)
    mod.__package__ = "metaevobox.baseline.metabbo"
    sys.modules[full_module_name] = mod
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


_parallel_env_get_attr_orig = None


@contextmanager
def lde_parallel_env_cost_std():
    """
    Temporarily patch ``ParallelEnv.get_env_attr`` so ``key == "cost"`` returns a
    rectangular ``(n_env, n_log)`` array.

    Several stock MetaBBO agents do ``np.array(env.get_env_attr("cost"))`` and
    then index ``[:, 0]`` / ``[:, -1]``. That fails when parallel envs have
    different cost-curve lengths. Padding shorter rows with their last cost keeps
    those first/final diagnostics meaningful without changing code under ``src/``.

    Must patch the same ``ParallelEnv`` class the loaded agent uses
    (``metaevobox.environment...``), not a duplicate loaded as top-level
    ``environment...``.
    """
    global _parallel_env_get_attr_orig
    import importlib

    pe_mod = importlib.import_module("metaevobox.environment.parallelenv.parallelenv")
    ParallelEnv = pe_mod.ParallelEnv

    if _parallel_env_get_attr_orig is None:
        _parallel_env_get_attr_orig = ParallelEnv.get_env_attr

    def _patched(self, key: str, id=None):
        v = _parallel_env_get_attr_orig(self, key, id)
        if key == "cost":
            rows = []
            for row in v:
                arr = np.asarray(row, dtype=np.float64).ravel()
                rows.append(arr)
            if not rows:
                return np.empty((0, 0), dtype=np.float64)
            max_len = max((len(row) for row in rows), default=0)
            if max_len <= 0:
                return np.full((len(rows), 1), np.nan, dtype=np.float64)
            out = np.full((len(rows), max_len), np.nan, dtype=np.float64)
            for i, row in enumerate(rows):
                if row.size == 0:
                    continue
                out[i, : row.size] = row
                if row.size < max_len:
                    out[i, row.size :] = row[-1]
            return out
        return v

    ParallelEnv.get_env_attr = _patched  # type: ignore[method-assign]
    try:
        yield
    finally:
        ParallelEnv.get_env_attr = _parallel_env_get_attr_orig  # type: ignore[method-assign]


def load_lde_class():
    mod = _exec_metabbo_file("lde.py", "metaevobox.baseline.metabbo.lde")
    _Base = mod.LDE

    class LDEWithVectorCostAttr(_Base):
        """Wraps stock ``LDE`` so parallel ``cost`` attributes are 2-D (examples only)."""

        def train_episode(self, *args, **kwargs):
            with lde_parallel_env_cost_std():
                return super().train_episode(*args, **kwargs)

        def rollout_episode(self, *args, **kwargs):
            with lde_parallel_env_cost_std():
                return super().rollout_episode(*args, **kwargs)

    return LDEWithVectorCostAttr


def load_lde_gp_class():
    mod = _exec_metabbo_file("lde_gp.py", "metaevobox.baseline.metabbo.lde_gp")
    return mod.LDE_GP


def load_deddqn_class():
    mod = _exec_metabbo_file("deddqn.py", "metaevobox.baseline.metabbo.deddqn")
    _Base = mod.DEDDQN

    class DEDDQNWithVectorCostAttr(_Base):
        """Wraps stock ``DEDDQN`` so parallel ``cost`` attributes are 2-D (examples only)."""

        def train_episode(self, *args, **kwargs):
            with lde_parallel_env_cost_std():
                return super().train_episode(*args, **kwargs)

    return DEDDQNWithVectorCostAttr


def load_rldas_class():
    mod = _exec_metabbo_file("rldas.py", "metaevobox.baseline.metabbo.rldas")
    _Base = mod.RLDAS

    class RLDASWithVectorCostAttr(_Base):
        """Wraps stock ``RLDAS`` so parallel ``cost`` attributes are 2-D (examples only)."""

        def train_episode(self, *args, **kwargs):
            with lde_parallel_env_cost_std():
                return super().train_episode(*args, **kwargs)

    return RLDASWithVectorCostAttr


def comparison_user_config(
    *,
    agent_subdir: str,
    max_learning_step: int = 2,
    train_batch_size: int = 2,
) -> dict:
    """Shared kwargs for ``Config()`` so LDE and LDE_GP see the same training setup."""
    out_root = REPO_ROOT / "output" / "lde_head_to_head"
    agent_dir = out_root / agent_subdir / "agents"
    log_dir = out_root / agent_subdir / "logs"
    agent_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    return {
        "train_problem": "bbob-10D",
        "train_difficulty": "easy",
        "user_train_problem_list": [4],
        "user_test_problem_list": [6],
        "train_batch_size": train_batch_size,
        "train_parallel_mode": "dummy",
        "end_mode": "step",
        "max_learning_step": max_learning_step,
        "n_checkpoint": 10,
        "agent_save_dir": str(agent_dir) + "/",
        "log_dir": str(log_dir) + "/",
        "no_tb": True,
        "device": "cpu",
        "upperbound": 5.0,
    }

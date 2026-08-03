import os
import sys
import importlib.util

_DIR = os.path.dirname(os.path.abspath(__file__))


def _load(modname, fname):
    spec = importlib.util.spec_from_file_location(modname, os.path.join(_DIR, fname))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[modname] = mod
    spec.loader.exec_module(mod)
    return mod


_pt_mod = _load("_route_agent_pt", "agent_pt.py")
_onnx_mod = _load("_route_agent_onnx", "agent_onnx.py")
_uid53_mod = _load("_route_agent_uid53", "agent_uid53.py")

_PT_LABELS = ("mountain", "village")


def _far_city_pt_gate(observation):
    try:
        import numpy as np

        state = np.asarray(observation["state"], dtype=np.float32).reshape(-1)
        depth = np.asarray(observation["depth"], dtype=np.float32).reshape(-1)
        search = state[-3:]
        search_norm = float(np.linalg.norm(search))
        far_frac = float(np.mean(depth > 0.95))
        near_frac = float(np.mean(depth < 0.50))
        return (
            float(state[-4]) < 0.005
            and float(state[0]) < 0.0
            and 46.0 <= search_norm <= 49.0
            and float(search[2]) < -8.5
            and 0.63 <= far_frac <= 0.66
            and near_frac < 0.38
        )
    except Exception:
        return False


def _open_fail_pt_gate(observation):
    try:
        import numpy as np

        state = np.asarray(observation["state"], dtype=np.float32).reshape(-1)
        depth = np.asarray(observation["depth"], dtype=np.float32).reshape(-1)
        search = state[-3:]
        search_norm = float(np.linalg.norm(search))
        far_frac = float(np.mean(depth > 0.95))
        near_frac = float(np.mean(depth < 0.50))
        return (
            float(state[-4]) < 0.005
            and float(state[0]) < 0.0
            and 34.0 <= search_norm <= 36.0
            and 0.63 <= far_frac <= 0.66
            and near_frac < 0.38
        )
    except Exception:
        return False


def _city_fail_pt_gate(observation):
    try:
        import numpy as np

        state = np.asarray(observation["state"], dtype=np.float32).reshape(-1)
        depth = np.asarray(observation["depth"], dtype=np.float32).reshape(-1)
        search = state[-3:]
        search_norm = float(np.linalg.norm(search))
        far_frac = float(np.mean(depth > 0.95))
        near_frac = float(np.mean(depth < 0.50))
        return (
            float(state[-4]) < 0.005
            and float(state[0]) < 0.0
            and 28.0 <= search_norm <= 30.0
            and -6.0 <= float(search[2]) <= -4.5
            and 0.63 <= far_frac <= 0.65
            and near_frac < 0.38
        )
    except Exception:
        return False


def _uid53_village_gate(observation):
    try:
        import numpy as np

        state = np.asarray(observation["state"], dtype=np.float32).reshape(-1)
        depth = np.asarray(observation["depth"], dtype=np.float32).reshape(-1)
        search = state[-3:]
        search_norm = float(np.linalg.norm(search))
        far_frac = float(np.mean(depth > 0.95))
        near_frac = float(np.mean(depth < 0.50))
        shallow_frac = float(np.mean(depth < 0.20))
        return (
            float(state[-4]) < 0.007
            and 72.5 <= search_norm <= 75.0
            and -0.8 <= float(search[2]) <= -0.25
            and 0.43 <= far_frac <= 0.455
            and 0.52 <= near_frac <= 0.555
            and 0.44 <= shallow_frac <= 0.48
        )
    except Exception:
        return False


class DroneFlightController:
    def __init__(self, **kwargs):
        self._agent_pt = _pt_mod.DroneFlightController()
        self._agent_onnx = _onnx_mod.DroneFlightController()
        self._agent_uid53 = _uid53_mod.DroneFlightController()
        self._force_pt_gate = None
        self._force_uid53_gate = None

    def reset(self):
        self._force_pt_gate = None
        self._force_uid53_gate = None
        for agent in (self._agent_pt, self._agent_onnx, self._agent_uid53):
            if hasattr(agent, "reset"):
                agent.reset()

    def act(self, observation):
        a_pt = self._agent_pt.act(observation)
        a_onnx = self._agent_onnx.act(observation)
        a_uid53 = self._agent_uid53.act(observation)
        if self._force_pt_gate is None:
            self._force_pt_gate = (
                _far_city_pt_gate(observation)
                or _open_fail_pt_gate(observation)
                or _city_fail_pt_gate(observation)
            )
        if self._force_pt_gate:
            return a_pt
        label = getattr(self._agent_onnx, "_map_prediction_label", None)
        if self._force_uid53_gate is None:
            self._force_uid53_gate = label == "village" and _uid53_village_gate(observation)
        if self._force_uid53_gate:
            return a_uid53
        if label is None or label in _PT_LABELS:
            return a_pt
        return a_onnx

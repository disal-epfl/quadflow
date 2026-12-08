"""
Reference velocities from the Python bindings of core, to check the viewer's model adapter.

Writes random points around each drone of Table I, the drone parameters and the velocities predicted by
quadflow_py.velocity_model_py (exhaustive centerline search, as in the viewer) to an .npz file. Then run

    AIRFLOW_PY_REFERENCE=<out.npz> cargo test --release python_reference

in app. Usage (from the repository root, in the environment with quadflow_py installed):

    python app/scripts/python_reference.py data/models/velocity_params.npz <out.npz>
"""
import sys

import numpy as np
import quadflow_py as qf

AIR_DENSITY = 1.2041
GRAVITY = 9.81
DRONES = [(0.0345, 0.092), (0.0404, 0.1005), (0.293, 0.220), (1.682, 0.421)]
CROSSFLOWS = [0.0, 0.5, 1.5, 3.0]
POINTS = 4000


def main(model_path: str, out_path: str) -> None:
    data = np.load(model_path)
    srts = np.ascontiguousarray(data["srts"], dtype=np.float32)
    opqs = np.ascontiguousarray(data["opqs_params"], dtype=np.float32)
    a, b, c = (float(v) for v in data["centerline_abc"])
    axes = [np.unique(srts[:, i]) for i in range(3)]
    grid = qf.GridConfigs(
        len(axes[0]), float(axes[0][0]), float(axes[0][-1]),
        len(axes[1]), float(axes[1][0]), float(axes[1][-1]),
        len(axes[2]), float(axes[2][0]), float(axes[2][-1]),
    )
    velocity_params = qf.VelocityParams(srts=srts, opqs_params=opqs)
    velocity_cfgs = qf.VelocityConfigs(num_threads=1, poly_order=opqs.shape[1] // 3 - 1)
    centerline_cfgs = qf.CenterlineConfigs(512, -15.0, 36, 4, 4)

    rng = np.random.default_rng(0)
    cases, points, uvws = [], [], []
    for mass, d in DRONES:
        scale_params = qf.ScaleParams(AIR_DENSITY, GRAVITY, mass, d, 1, 0, 0, 0)
        induced_vel = qf.calc_induced_velocity_py(scale_params)
        for u_inf in CROSSFLOWS:
            xyzs = np.empty((POINTS, 3), dtype=np.float32)
            xyzs[:, 0] = rng.uniform(-12.0, 4.0, POINTS) * d
            xyzs[:, 1] = rng.uniform(-4.0, 4.0, POINTS) * d
            xyzs[:, 2] = rng.uniform(-12.0, 4.0, POINTS) * d
            centerline_params = qf.CenterlineParams(a, b, 1.0 / a, 1.0 / b, c, d, u_inf, induced_vel)
            uvw = qf.velocity_model_py(
                xyzs, scale_params, velocity_params, velocity_cfgs, grid, centerline_params, centerline_cfgs, None
            )
            cases.append([mass, d, u_inf])
            points.append(xyzs)
            uvws.append(uvw.astype(np.float32))
    np.savez(
        out_path,
        cases=np.asarray(cases, dtype=np.float32),
        points=np.stack(points),
        uvws=np.stack(uvws),
    )
    print(f"wrote {len(cases)} cases × {POINTS} points to {out_path}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

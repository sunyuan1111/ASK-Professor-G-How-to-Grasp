"""Headless offline demo of Ask Professor G: tests, cached pipeline, CEM figure protocol.

Results go to $OUT_DIR, or to a new temporary directory.
"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import trimesh
import yaml

from ask_professor_g.gripper_axes import local_gripper_axes
from ask_professor_g.optimization.cem import state_to_pose_matrix
from ask_professor_g.visualization.real_gripper import build_real_gripper_meshes

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "docs/media/lamp_wsg50_readme_clean/cem_refinement_traces.json"
MESH = ROOT / "data/objects/3D_Dollhouse_Lamp/meshes/model.obj"


def run(*args):
    """Run a repository command and return True if it succeeded."""
    print("[demo] $ python", " ".join(args), flush=True)
    return subprocess.run([sys.executable, *args], cwd=ROOT, check=False).returncode == 0


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def summarise(name, traces):
    """Same summary as the authors' figure: median drop, best objective, best trace."""
    drop = 100 * (1 - np.median([t["normalized_history"][-1] for t in traces]))
    best = min(traces, key=lambda t: t["history"][-1])
    print(f"[demo] CEM {name}: {len(traces)} traces, median objective drop {drop:.1f} %, "
          f"best final objective {best['history'][-1]:.6f}, best trace {best['type'][:60]}")
    for t in traces:
        print(f"[demo]   trace {t['trace']:2d} {t['type'][:32]:32s} "
              f"{t['history'][0]:.6f} -> {t['history'][-1]:.6f} (x{t['normalized_history'][-1]:.3f})")
    return drop, best


def jaw_check(label, states):
    """Information only: does the object lie between the open jaws, and do the meshes collide?

    The opening is fixed at s0 = 0.27 (29.0 mm), the pre-grasp value of our run and the opening
    printed in the authors' final_grasp_diagnostics.png, because the CEM leaves s0 to s2 random.
    """
    config = yaml.safe_load((ROOT / "configs/grippers.yaml").read_text(encoding="utf-8"))
    gripper = config["grippers"]["wsg_50"]
    mesh = trimesh.load(MESH, force="mesh")
    manager = trimesh.collision.CollisionManager()
    manager.add_object("object", mesh)
    axes = local_gripper_axes(gripper)
    collisions = 0
    for state in states:
        state = np.array(list(state[:6]) + [0.27, 0.0, 0.0])
        pose = state_to_pose_matrix(state)
        closing = pose[:3, :3] @ axes["local_closing_axis"]
        origin = pose[:3, 3] + 0.010 * (pose[:3, :3] @ axes["local_tcp_axis"])
        hits, _, _ = mesh.ray.intersects_location([origin - 0.1 * closing], [closing])
        offsets = sorted((hits - origin) @ closing * 1000) if len(hits) else []
        real = build_real_gripper_meshes(
            state=state, gripper=gripper, urdf_path=ROOT / gripper["urdf"],
            glpca_path=ROOT / gripper["glpca"])
        touching = [i for i, part in enumerate(real.meshes) if manager.in_collision_single(part)]
        collisions += bool(touching)
        print(f"[demo]   {label}: 10 mm past the TCP the object spans "
              f"{[round(float(v), 1) for v in offsets]} mm along the closing axis "
              f"(jaws at +-14.5), gripper parts intersecting it: {touching}")
    print(f"[demo]   {label}: {collisions}/{len(states)} open pre-grasps intersect the object")


def main():
    out = Path(os.environ.get("OUT_DIR") or tempfile.mkdtemp(prefix="askg_"))
    print("[demo] output:", out)
    c1 = run("-m", "pytest", "-q", "-p", "no:cacheprovider")

    ok, losses, report = True, [], {}
    for index in (1, 2):
        run_dir = out / f"cached_{index}"
        ok &= run("scripts/run_pipeline.py", "--config", "configs/default.yaml", "--cached",
                  "--example", "examples/cached", "--run-dir", str(run_dir))
        renderer = load(run_dir / "render/render_metadata.json")
        source = load(run_dir / "geometry_probing_results.json").get("source")
        report = load(run_dir / "final_grasp_report.json")
        losses.append(report["loss"])
        flags = report["diagnostics"]
        print(f"[demo] run {index}: renderer={renderer.get('renderer', 'fallback')} "
              f"{renderer.get('fallback_reason', '')} geometry={source}")
        print(f"[demo] run {index}: best={report['best_type']} loss={report['loss']:.6f} "
              f"target {report['target_distance_m'] * 1000:.2f} mm, "
              f"opening {report['opening_m'] * 1000:.1f} mm for width "
              f"{report['measured_width_m'] * 1000:.1f} mm, {flags}")
        ok &= renderer.get("renderer") == "pyrender" and "pyrender" in str(source)
        ok &= all(flags[k] == "OK" for k in ("target_alignment", "opening", "surface_distance"))
    c2 = bool(ok and losses[0] == losses[1])

    traces_path = out / "cem_traces.json"
    done = run("scripts/generate_docs_cem_figure.py", "--run-dir", str(out / "cached_1"),
               "--output", str(out / "cem_refinement.png"), "--trace-json", str(traces_path))
    ref_drop, _ = summarise("authors' shipped traces", load(REFERENCE)["traces"])
    c3 = False
    if done:
        drop, best = summarise("this run", load(traces_path)["traces"])
        c3 = bool(abs(drop - ref_drop) <= 15 and "stem" in best["type"].lower())

    print("[demo] jaw check of the stem grasps (information only):")
    jaw_check("pipeline best", [load(out / "cached_1/step3_output.json")["grasps"][0]["result"]])
    for label, path in (("our CEM traces", traces_path), ("authors' shipped traces", REFERENCE)):
        jaw_check(label, [t["result"] for t in load(path)["traces"]
                          if t["label"] == "mid-stem" or "Stem_Pinch" in t["type"]])
    print(f"[demo] C1 tests={c1}  C2 cached pipeline={c2}  C3 CEM protocol={c3}")
    passed = c1 and c2 and c3
    print("[demo] RESULT:", "PASS" if passed else "FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())

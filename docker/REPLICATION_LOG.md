---
venue: IROS
year: 2026
repo: sunyuan1111__ASK-Professor-G-How-to-Grasp
url: https://github.com/sunyuan1111/ASK-Professor-G-How-to-Grasp
commit: f823134
paper: "Ask Professor G. How to Grasp: Training-Free Cross-Gripper Grasping from an RGB-D Observation and a Gripper URDF"
languages: Python
ros: none
upstream_docker: none
replication_files: Dockerfile, Dockerfile.dockerignore, docker/run_demo.py, docker/fetch_lfs.py
base_image: python:3.11-slim-bookworm
gpu_required: "no"
data: bundled (Git LFS; 21 objects, 2.5 MB, fetched in the build - WSG-50 gripper and 3D_Dollhouse_Lamp)
demo: repo tests, offline cached pipeline twice (PyRender RGB-D, geometry probe, CEM, reports), the authors' CEM figure protocol against their shipped traces, jaw collision check
run_command: docker build -t osrr/sunyuan1111__ask-professor-g-how-to-grasp:demo . && docker run --rm osrr/sunyuan1111__ask-professor-g-how-to-grasp:demo
result: partial
result_detail: "Offline part only (WSG-50 + lamp, cached LLM answers): 22/22 tests, cached pipeline repeatable with all report flags OK (opening 29.0 mm, as in the authors' image); demo prints FAIL because the CEM median objective drop is 26.0 % vs 54.6 % shipped (different LLM candidates); LLM stages not run (paid API); success rates not testable (no evaluation code); paper text not obtained"
fixes: Git LFS files fetched in the build with checksums; libGLU added (without it PyRender fails and the pipeline uses its orthographic fallback, with no console message); Mesa EGL for headless rendering; versions pinned
image_size: 843 MB
build_minutes: 1
work_minutes: 12
date: "2026-12-21"
---

## Summary

Ask Professor G asks an LLM for 2D grasp points, search boxes and a loss function, and refines the grasp with the
Cross-Entropy Method (CEM). The offline part of the repository runs on CPU: all 22 tests pass, and the cached
WSG-50 / dollhouse-lamp example gives a stem grasp that the repository's own report marks OK, identically in every run.
The demo still ends with `RESULT: FAIL`, because one of three criteria fixed beforehand is missed: our CEM runs lower the
objective by 26.0 % (median), against 54.6 % in the authors' shipped traces. The paper's claims (success rates across
grippers, in simulation and on hardware) were not tested: the LLM stages need a paid API and the repository has no
evaluation code.

## Repository

- `src/ask_professor_g`: NumPy pipeline (`cli.py`), PyRender rendering, geometry probe, CEM, visualisation.
- `examples/cached`: stored stage 0 and stage 1 answers and a loss, for offline use.
- `docs/media/lamp_wsg50_readme_clean`: images and CEM traces of one authors' run, used here as the reference.
- `data/`: 12 gripper folders and 89 object folders, but only `wsg_50` and `3D_Dollhouse_Lamp` are registered in `configs/`.
- No MuJoCo or success-rate code: a search for "mujoco" in `src`, `scripts` and `tests` finds nothing.

## Steps

1. **Paper.** OpenReview answered HTTP 403 to the automated PDF download, and a web and an arXiv search found no other
   copy. The text was therefore not read. What is quoted from the paper comes from the project page in `docs/`.
2. **Assets.** A clone without LFS has 920 LFS pointers (919 in `data/`, plus `fig1.png`); the README asks for
   `git lfs pull`. The build fetches the 21 objects needed through the public LFS API and checks their SHA-256.
3. **Pass criterion**, written before the first build or run, and not changed since. The shipped reference
   traces had been looked at by then:

   - C1: the repository's own test suite passes completely.
   - C2: the cached pipeline with configs/default.yaml renders with PyRender (not the orthographic fallback), probes geometry from the depth image, and final_grasp_report.json marks target alignment, opening and surface distance OK (README, "Reproduction Checks"); two runs give the same best loss.
   - C3: the authors' CEM figure protocol (scripts/generate_docs_cem_figure.py: 500 samples, 50 elites, 20 iterations, 10 traces, seed 2026) on our cached run: median objective drop within 15 percentage points of the shipped 54.6 %, and best trace on a stem grasp (shipped: mid-stem).
   - Information only, not a criterion: do the jaws of the best grasp enclose the object, and does the gripper mesh collide with it.
   - Not testable, whatever the outcome above: LLM stages (paid Gemini API) and the MuJoCo/real success rates (no evaluation code in the repository). Therefore at most partial.

4. **Run 1: C2 and C3 fail.** `PyRender unavailable or failed: Library "GLU" not found`. The pipeline catches any
   rendering error (`rendering/pyrender_engine.py:38`) and continues with an orthographic drawing. The README documents
   this fallback. Nothing is printed on the console and every flag in `final_grasp_report.json` was still OK; the fallback
   is recorded in `render_metadata.json`, in the `source` field of `geometry_probing_results.json` and in the title drawn
   on the image. The README does not list system packages. The missing library was a gap in our image, fixed by adding
   `libglu1-mesa`. The criterion already required PyRender.
5. **Run 2: C1 and C2 pass, C3 fails.** The jaw check showed a finger intersecting the lamp in our best grasp.
6. **Run 3**: the jaw check was extended to the CEM traces, ours and the authors'. **Run 4**: final image; its result
   lines are the same as in run 3.
7. **Unpinned install.** `pip install ".[test,geometry,render]"` as in the README (NumPy 2.4.6, trimesh 5.2.6) also
   renders with PyRender and passes 22 tests, so the pins are only for repeatability.

All runs were on the CPU, without GPU; the build compiles nothing in parallel.

## Result

| Quantity (WSG-50, lamp) | Authors' shipped run | Ours (cached example) |
| --- | --- | --- |
| Best grasp | mid stem | middle stem |
| Best loss, pipeline | 0.0006 | 0.0002 |
| Distance to target | 0.2 mm | 0.15 mm |
| Nearest object distance | 6.7 mm | 6.1 mm |
| Surface clearance | 6.3 mm | 6.4 mm |
| Measured width / opening | 16.4 / 29.0 mm | 16.3 / 29.0 mm |
| Closing axis / TCP axis alignment | 0.976 / 0.963 | 0.996 / 0.977 |
| CEM figure: median objective drop | 54.6 % | **26.0 %** (criterion: 39.6 to 69.6 %) |
| CEM figure: best final objective | 0.000473 | 0.000103 |
| Open pre-grasp intersects the lamp (our check, stem traces) | 0 of 5 | 2 of 5, and the pipeline's best grasp |

Authors' values: `final_grasp_diagnostics.png` and `cem_refinement_traces.json` in `docs/media/lamp_wsg50_readme_clean`.
Our summary code gives 54.6 % and 0.000473 on their traces, the same as printed in their figure. Loss values are not
comparable in absolute terms, because the loss functions differ.

```
[demo] run 2: renderer=pyrender  geometry=pyrender_depth_geometry_probe
[demo] run 2: best=SideY_Stem_Pinch_1 loss=0.000186 target 0.15 mm, opening 29.0 mm for width 16.3 mm, {... all 'OK'}
[demo] CEM authors' shipped traces: 10 traces, median objective drop 54.6 %, best final objective 0.000473, ...
[demo] CEM this run: 10 traces, median objective drop 26.0 %, best final objective 0.000103, best trace SideY_Stem_Pinch_1
[demo]   trace  1 SideY_Stem_Pinch_1               0.001088 -> 0.000103 (x0.095)
[demo]   trace  2 SideX_Head_Grasp_1               0.069140 -> 0.069111 (x1.000)
[demo]   pipeline best: 1/1 open pre-grasps intersect the object
[demo]   our CEM traces: 2/5 open pre-grasps intersect the object
[demo]   authors' shipped traces: 0/5 open pre-grasps intersect the object
[demo] C1 tests=True  C2 cached pipeline=True  C3 CEM protocol=False
[demo] RESULT: FAIL
```

**Why C3 fails.** The ten traces cycle through the candidates of the run. The cached example has two: the stem grasp, whose
objective falls by 52 to 94 %, and the head grasp, which stays within 0.4 % of its first value. Half of the traces are head
grasps, so the median lies between the two groups. The authors' run had other candidates (mid stem, base wall, lower stem,
shade), and its stage 1 file and loss are not in the repository, so the same comparison cannot be made exactly.

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/sunyuan1111__ASK-Professor-G-How-to-Grasp.git
cd sunyuan1111__ASK-Professor-G-How-to-Grasp
docker build -t osrr/sunyuan1111__ask-professor-g-how-to-grasp:demo .
docker run --rm osrr/sunyuan1111__ask-professor-g-how-to-grasp:demo
```

The run takes about 20 seconds and exits with status 1 (`RESULT: FAIL`). To keep the images, create a world-writable `out`
folder and add `-v "$PWD/out:/out" -e OUT_DIR=/out`.

## Limitations / notes

- The LLM stages (Gemini 3 Pro in the paper, according to the README) were not run, and no other model was substituted.
- The cached mode does not use the cached loss: `cli.py:479-480` overwrites `step2_loss.py` with a template built from the
  stage 1 file. The run therefore tests the renderer, the probe and CEM, but not an LLM-written loss.
- The finger intersection is invisible to the repository's report, whose flags are all OK. In our best grasp the lamp spans
  -3.9 to 11.6 mm along the closing axis, 10 mm past the TCP, with the jaws at about 14.5 mm on each side. The template loss
  has no gripper-body collision term. Whether an LLM-written loss would avoid this was not tested.
- The jaw check is ours: visual meshes, opening fixed at s0 = 0.27, no physics. It is not a grasp success rate.
- One gripper and one object only; the cross-gripper claim was not tested. The other grippers would need configuration
  entries that the repository does not provide.
- Open question for the authors: could they release the stage 0 to 2 outputs of the shipped lamp run, and the MuJoCo
  evaluation?

## Reviewer note (2026-12-21)

- Checked against the raw logs of runs 1 to 4 and the authors' `final_grasp_diagnostics.png`: the table, the trace values, the libGLU fallback of run 1 and the jaw check agree with the text. `cli.py:479-480` does replace the cached loss with a template.
- The result stays `partial`: only the offline path of one gripper and one object ran, the demo prints `FAIL` on C3, and none of the paper's claims (LLM stages, success rates, other grippers) was tested.
- C3 compares runs with different LLM candidates, so its failure does not show a defect in the code. The criterion was fixed after looking at the shipped traces, but before our first run, and was not changed.

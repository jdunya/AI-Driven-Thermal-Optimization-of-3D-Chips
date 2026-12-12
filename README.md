# AI-Driven Thermal Optimization of 3D Chips

This project uses a self-contained finite-element thermal twin of a
logic-on-memory stack. Phase 1 implements and checks the simulator. Phase 2
generates a simulation dataset for the later surrogate and optimization work.

## Phase 1 model

The solver evaluates the steady-state heat equation

```text
-div(k grad(T)) = q
```

with piecewise thermal conductivity, separate logic and memory heat sources,
adiabatic side and bottom surfaces, and convection at the top heat spreader.
The default stack, from bottom to top, is:

1. Package substrate
2. Memory tier
3. Bonding layer
4. Logic tier
5. Thermal interface material
6. Copper heat spreader

This is a deliberately simplified research model, not a production package
model. Its purpose is to generate physically consistent data and expose clear
design trade-offs. Material values and boundary conditions must be cited and
refined before the final paper.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -e ".[dev]"
```

## Run the baseline

```powershell
.\.venv\Scripts\python scripts\run_baseline.py
```

The command reports peak logic and memory temperatures, solver size, runtime,
and energy-balance error.

## Validate the model

```powershell
.\.venv\Scripts\python -m pytest
```

The initial checks verify that:

- zero power returns ambient temperature;
- increasing logic power increases peak logic temperature;
- generated heat equals heat removed through the cooled surface; and
- all powered layers remain above ambient temperature.

Check mesh sensitivity separately with:

```powershell
.\.venv\Scripts\python scripts\check_mesh_convergence.py
```

## Current limitations

- Steady-state behavior only; no thermal capacitance or transient workloads.
- Temperature-independent and isotropic material properties.
- Uniform heat generation inside centered rectangular active regions.
- Convection only at the top surface; board-level cooling is omitted.
- No vias, microbumps, interposers, or contact-resistance model yet.
- Geometry and nominal material values are illustrative until sourced.

## Phase 2 dataset

```powershell
.\.venv\Scripts\python scripts\generate_dataset.py
```

The default seed is `2026`. The generator writes `thermal_dataset.csv`,
`metadata.json`, and `thermal_cross_sections.png` to `outputs/dataset`.
The metadata records inputs, bounds, tool versions, and numerical checks.
Timing columns vary between runs. The generated outputs are committed so the results can be read without rerunning anything.

| Varied input | Range | What it changes |
|---|---:|---|
| Logic power | 15-70 W | Heat dissipated in the logic tier |
| Memory power | 5-25 W | Heat dissipated in the memory tier |
| Thermal interface material (TIM) thickness | 50-150 um | Length of the conduction path through the TIM |
| TIM conductivity | 3-8 W/(m K) | Resistance of the TIM to heat flow |
| Effective top convection coefficient | 10,000-25,000 W/(m^2 K) | Heat removal at the top boundary |

These are study bounds around the prototype operating point, chosen to
include cool and overheated designs, not measurements or vendor specs.
The geometry and ambient temperature (25 degC) are fixed. The effective
coefficient represents cooling at the boundary, not ordinary air convection.
The assumed study limits are 95 degC for logic and 85 degC for memory.
They define feasibility in this experiment only.

| Split | Rows | Purpose |
|---|---:|---|
| Train | 256 | Fit the models and any input scaling |
| Validation | 64 | Choose settings without looking at the test set |
| Test | 64 | Measure accuracy on new configurations within the study bounds |
| Corner | 32 | Exercise all combinations of low and high input bounds |
| Boundary | 16 | Eight pairs just below and just above a thermal limit |

The first three splits use independent, seeded Latin hypercube designs.
This samples every interval along each input axis within a split, giving
more even coverage than simply drawing inputs at random. The boundary cases
vary only logic power within each pair. The two stress splits are for
evaluation only, not training or tuning.

Use only the five varied inputs as model features. The regression targets
are peak logic and memory temperatures. The thermal margin and feasibility
flag are derived from those targets, so using them as features would leak
the answer. Timing and energy balance are diagnostic columns, not features.

Each solve checks that the requested power matches integrated heat generation
and removal. With the default seed, finer-mesh reruns of all 48 stress cases
changed the reported peaks by at most 0.17 degC and did not change any of
their feasibility labels. These are numerical consistency checks, not
validation against physical hardware. Near-limit designs selected in later
phases should still be rechecked with the finite-element model.

## Phase 3 temperature surrogates

```powershell
.\.venv\Scripts\python -m pip install -e ".[dev,ml]"
.\.venv\Scripts\python scripts\train_surrogates.py
```

The script compares ridge regression (degrees 1-3) with separate Gaussian
processes for logic and memory (Matérn kernels with smoothness 1.5 or 2.5).
It fits each candidate and its preprocessing only on the training split,
selects the lowest mean absolute error (MAE) per family on validation, and
keeps those models frozen for the three held-out evaluations.

| Split | Cubic ridge MAE, logic / memory (degC) | GP MAE, logic / memory (degC) |
|---|---:|---:|
| Test (64) | 0.177 / 0.175 | 0.036 / 0.036 |
| Corner (32) | 1.137 / 1.128 | 0.744 / 0.728 |
| Near-limit (16) | 0.109 / 0.108 | 0.020 / 0.021 |

The selected Matérn-5/2 GP was about 116 times faster than the full FEM
pipeline at median single-design latency in one local run (about 0.74 ms
versus 85 ms). The GP timing includes both tiers and their uncertainty
estimates but excludes training and model loading. Timing is machine dependent.
The GP fit hit the upper kernel length-scale bound for memory power; the
fitted length scales should not be read as physical sensitivity estimates.

For a conservative screening decision, the script adds a buffer to each
temperature prediction. It sets the buffer multiplier using the worse
standardized underprediction across both tiers on each validation row.
Both FEM temperatures fell below their respective buffered predictions in
61/64 test cases, 29/32 corners, and 16/16 near-limit cases. This is empirical
coverage, not a formal guarantee: the same validation set was used for model
selection and calibration, and corners are not drawn like validation cases.

The GP's mean predictions did not falsely accept any configuration among
the 43 they accepted across these splits. Buffering also had zero false
accepts but rejected one FEM-feasible corner. Zero observed false accepts
does not imply zero risk. Verify any optimizer-selected design with FEM.

`outputs/surrogate` contains the metrics JSON, per-design predictions CSV,
error plot, and local `models.joblib` artifact. Load only model artifacts
generated by this project or otherwise trusted.

## Phase 4 constrained search

```powershell
.\.venv\Scripts\python scripts\optimize_stack.py
```

Maximize logic power at a fixed 20 W memory load with the effective cooling
coefficient capped at 20,000 W/(m^2 K). The search considers 8,400 discrete
configurations: logic power in 1 W steps, TIM thickness in 25 um steps, TIM
conductivity in 1 W/(m K) steps, and cooling in 2,500 W/(m^2 K) steps. Both
Phase 2 temperature limits apply. Power is the objective, not a measured
performance metric.

For each of ten seeds, all three methods use the same four initial FEM
designs and the same budget of 16 nominal FEM evaluations. Random search
follows a seeded permutation. Power-only search checks the highest remaining
power without using the thermal constraints. Bayesian search starts with
the Phase 3 GPs and updates their predictions with each trial's own FEM
observations, holding the fitted kernels fixed. It ranks designs by their
potential gain in power times the probability of passing both limits; the
joint probability is approximated by multiplying the two GP probabilities.
Before it has a feasible design, it ranks by feasibility alone. This is a
search heuristic, not a guarantee that each design it tries will pass.

| Method | Trials with a verified design | Median verified power (W), successful trials only | Best verified power (W) | Over-limit nominal evaluations (out of 160) |
|---|---:|---:|---:|---:|
| Random | 9/10 | 31 | 36 | 127 |
| Power only | 7/10 | 23 | 34 | 149 |
| Bayesian | 10/10 | 51 | 51 | 136 |

Bayesian search first reached 51 W after five or six nominal solves in
every trial. The finest mesh used here reports 83.06 degC logic and
84.46 degC memory at that point, with a 50 um TIM, 8 W/(m K) TIM
conductivity, and maximum allowed cooling. Holding those settings fixed,
52 W reaches 85.32 degC in memory. The independent corner power sweep gives
the same 51 W reference for that particular stack, not proof of a global
optimum across all packages or cooling systems.

The comparison measures **additional** FEM evaluations after model training;
it does not charge the 256 training runs or Phase 3 validation runs to the
16-run budget. Refined verification is accounted for separately. The
simulator caches identical designs across trials to save runtime without
passing any previous trial's observations to another search. The fixed-budget
experiment keeps testing after the best design is found, so it does not
show a reduction in violation count versus random search. It also does not
show an end-to-end speedup over engineering search without a trained model.

`outputs/optimization` contains `trials.csv`, `results.json`, and
`convergence.png`. The plot shows median best feasible power and the
interquartile range at each step; zero means no feasible design found yet.

## Course deliverables

| Deliverable | Location |
|---|---|
| Final report | [Word document](paper/Final%20Report%20-%20Dunya%20Thermal.docx) |
| Executed Jupyter walkthrough | [Notebook with saved figures and results](notebooks/thermal_walkthrough.ipynb) |
| Gradio thermal explorer | [`scripts/demo.py`](scripts/demo.py), hosted entry point [`app.py`](app.py) |
| Presentation | [Final slides](presentation/Dunya_Jayden_AI4Semi_Final_Project.pptx) |

Hosted demo: **[3D Chip Thermal Explorer](https://ai-driven-thermal-optimization-of-3d.onrender.com/)**. It runs on Render's free tier, so the first load after idle can take about a minute.

## Reproduce the results

From the project root, set up the environment and regenerate the results:

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -e ".[dev,ml,demo,notebook]"
.\.venv\Scripts\python scripts\generate_dataset.py
.\.venv\Scripts\python scripts\train_surrogates.py
.\.venv\Scripts\python scripts\optimize_stack.py
```

Open the notebook in VS Code or Jupyter using the project's `.venv` kernel.
The existing outputs can be read without executing it. On a fresh checkout,
the first cell runs the three experiment scripts when the artifacts are
missing. After editing the experiments, rerun the scripts before rerunning
the notebook to refresh its tables and figures.

## Run the Gradio demo

Launch the demo with `.\.venv\Scripts\python scripts\demo.py` and open the
local URL printed in the terminal. Select the 51 W and 52 W examples with
the refined FEM checkbox enabled to see memory cross its study limit. The
app binds to localhost and does not create a public link.

## Host the demo (Render)
The demo is deployed from this repository as a Render web service on the free tier.

- Build command: `pip install -r requirements.txt`
- Start command: `python app.py`
- Environment variables: `GRADIO_SERVER_NAME=0.0.0.0`, `GRADIO_SERVER_PORT=10000`, `PYTHON_VERSION=3.12.3`

## AI assistance disclosure

I used AI as a helper on this project. It helped me brainstorm approaches, find and check related-work sources, organize and debug the code, visualize the results, prepare presentation notes and Q&A practice, and review my report for errors. I designed the project, (ran the experiments, wrote the report text), and checked the results myself, and I can explain every part of the work.

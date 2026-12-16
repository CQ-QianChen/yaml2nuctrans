import copy
import io
import math
import sys
from collections import Counter
from contextlib import redirect_stdout, suppress
from pathlib import Path

import numpy as np
import yaml

from yaml2nuctrans.config.generate_ogs_prj import generate_ogsprj
from yaml2nuctrans.config.ogs_sim_config import SimulationConfig
from yaml2nuctrans.convergence.refinement_study import (
    SECONDS_PER_YEAR,
    default_mesh_params,
    run_mesh_refinement_study,
    run_time_refinement_study,
)
from yaml2nuctrans.convergence.solver_log import (
    check_solver_convergence,
    solver_problems,
)
from yaml2nuctrans.convergence.stiffness import (
    compute_stiffness,
    find_stiffest_case,
    first_time_step,
)
from yaml2nuctrans.meshing.mesh_1d import CreateMesh1D
from yaml2nuctrans.primary_parameters.geometry import GeometryData
from yaml2nuctrans.primary_parameters.nuclide_database import NuclideData
from yaml2nuctrans.primary_parameters.rock_database import RockData
from yaml2nuctrans.read_results.read_ogs_model_results import read_vtu_field
from yaml2nuctrans.sampling.apply_sampled_data import apply_sample, load_sampled_data

# Refine the whole mesh: mz_min alone only refines the source, as the
# element size grows to mz_max within the control distances around it.
REFINED_MESH_PARAMS = ("dz_min", "dz_max", "mz_min", "mz_max")
REPORT_NAME = "discretization_check.txt"
# Fewer elements across the front than this, and the runs may agree
# without resolving it.
MIN_ELEMENTS_ACROSS = 2.0
# Above this grid Peclet number v h / D_a, FCT's numerical diffusion (up to
# v h / 2) exceeds D_a. Warned on only when `_numerical_widths` cannot run.
MAX_GRID_PECLET = 2.0
# Largest relative spread of p between the two finest triples of runs.
MAX_ORDER_SPREAD = 0.2
# Distinct warning lines of the OGS logs listed under a study's solver table.
MAX_WARNING_LINES = 10
SOLVER_COLUMNS = f"{'run':<24}{'accepted':>10}{'rejected':>10}{'max Picard':>12}"


def refine_time_stepping(sim_config, factor):
    """Copy of `sim_config` with the time steps divided by `factor` and the
    repeats and output `each_steps` multiplied by it, so the output times
    stay the same."""
    if factor < 1 or int(factor) != factor:
        raise ValueError(
            f"The time refinement factor must be a whole number >= 1, got {factor}."
        )
    factor = int(factor)
    refined = copy.deepcopy(sim_config)
    if factor == 1:
        return refined
    stepping_type = sim_config.sim_setup.timeloop.time_stepping.time_stepping_type
    if stepping_type != "FixedTimeStepping":
        raise ValueError(
            f"Time refinement needs FixedTimeStepping, got '{stepping_type}': "
            "output times are set in steps, so they would move."
        )
    stepping = refined.sim_setup.timeloop.time_stepping
    output = refined.sim_setup.timeloop.output
    stepping.time_steps = [dt / factor for dt in stepping.time_steps]
    stepping.repeats = [repeat * factor for repeat in stepping.repeats]
    output.each_steps = [steps * factor for steps in output.each_steps]
    return refined


def time_steps_until(sim_config, elapsed):
    """Time steps up to `elapsed` s after t_initial, the last one cut to end
    there; None unless FixedTimeStepping."""
    stepping = sim_config.sim_setup.timeloop.time_stepping
    if stepping.time_stepping_type != "FixedTimeStepping":
        return None
    steps, total = [], 0.0
    for dt, repeat in zip(stepping.time_steps, stepping.repeats):
        for _ in range(int(repeat)):
            if total >= elapsed * (1.0 - 1.0e-12):
                return steps
            steps.append(min(float(dt), elapsed - total))
            total += steps[-1]
    return steps


def resolution(z, stiffness, source, dt, elapsed, steps=None):
    """How well the mesh nodes `z` resolve the narrowest front after the
    first step `dt` and at `elapsed` s after t_initial: a dict with "rock",
    "nuclide", "apparent_diffusivity" and "first_step"/"comparison" as
    (front width, largest element there) in m, None once the front has left
    the domain; with advection also "advection" and "numerical". None
    without a diffusive layer.

    Without advection the front is sqrt(D_a t) wide, in the reached layer
    with the smallest D_a; with advection it moves with the flow
    (`_advected_front`).
    """
    flux = stiffness.get("darcy_flux", 0.0)
    if flux:
        return _advected_resolution(
            z, stiffness["reached_layers"], source, flux > 0, dt, elapsed, steps
        )
    diffusive = [
        layer
        for layer in stiffness["reached_layers"]
        if layer["apparent_diffusivity"] > 0
    ]
    if not diffusive:
        return None
    layer = min(diffusive, key=lambda item: item["apparent_diffusivity"])
    bottom, top = layer["bottom"], layer["top"]
    low, high = source
    fronts = [edge for edge in (low, high) if bottom <= edge <= top]
    if not fronts:
        fronts = [bottom] if bottom >= high else [top] if top <= low else [bottom, top]
    report = {
        "rock": layer["rock"],
        "nuclide": layer["nuclide"],
        "apparent_diffusivity": layer["apparent_diffusivity"],
    }
    for key, time in (("first_step", dt), ("comparison", elapsed)):
        width = math.sqrt(layer["apparent_diffusivity"] * time)
        report[key] = (width, _largest_element(z, fronts, width, bottom, top))
    return report


def _largest_element(z, fronts, width, bottom, top):
    """Largest element within `width` of a front, inside [bottom, top], m."""
    sizes = np.diff(z)
    touching = np.zeros(len(sizes), dtype=bool)
    for front in fronts:
        lower, upper = max(front - width, bottom), min(front + width, top)
        touching |= (z[1:] > lower) & (z[:-1] < upper)
    return float(sizes[touching].max()) if touching.any() else math.nan


def _advected_front(layers, start, upward, time):
    """(z, layer, width) of the leading edge of a plume leaving `start`,
    after `time` s; None once it has left the layers. The edge moves at
    each layer's retarded velocity v and is v sqrt(sum D_a,i t_i / v_i^2)
    wide."""
    position, remaining, time_variance = start, time, 0.0
    while True:
        layer = next(
            (
                item
                for item in layers
                if (
                    item["bottom"] <= position < item["top"]
                    if upward
                    else item["bottom"] < position <= item["top"]
                )
            ),
            None,
        )
        if layer is None:
            return None
        velocity = layer["velocity"]
        exit_z = layer["top"] if upward else layer["bottom"]
        crossing = abs(exit_z - position) / velocity
        time_variance += layer["apparent_diffusivity"] * min(crossing, remaining) / velocity**2
        if crossing >= remaining:
            position += velocity * remaining if upward else -velocity * remaining
            return position, layer, velocity * math.sqrt(time_variance)
        position, remaining = exit_z, remaining - crossing


def _numerical_widths(z, layers, start, upward, steps):
    """Arrival-time variances (s^2) that numerical diffusion adds to the
    advected front over `steps`, as (from the time steps, from the mesh);
    None if the front leaves the layers. BackwardEuler adds a numerical
    diffusion of about v^2 dt / 2, FCT up to v h / 2 while the front spans
    fewer than MIN_ELEMENTS_ACROSS elements."""
    sizes = np.diff(z)
    time = diffusion = from_steps = from_mesh = 0.0
    for dt in steps:
        front = _advected_front(layers, start, upward, time + dt / 2)
        time += dt
        if front is None:
            return None
        position, layer, _ = front
        velocity = layer["velocity"]
        element = sizes[min(max(int(np.searchsorted(z, position)) - 1, 0), len(sizes) - 1)]
        diffusion += layer["apparent_diffusivity"] * dt / velocity**2
        from_steps += dt * dt / 2  # (v^2 dt / 2) dt / v^2
        width = velocity * math.sqrt(diffusion + from_steps + from_mesh)
        if width < MIN_ELEMENTS_ACROSS * element:
            from_mesh += element * dt / (2 * velocity)  # (v h / 2) dt / v^2
    return from_steps, from_mesh


def _advected_resolution(z, reached_layers, source, upward, dt, elapsed, steps):
    start = source[1] if upward else source[0]
    best = None
    for nuclide in dict.fromkeys(layer["nuclide"] for layer in reached_layers):
        layers = [layer for layer in reached_layers if layer["nuclide"] == nuclide]
        fronts = {
            key: _advected_front(layers, start, upward, time)
            for key, time in (("first_step", dt), ("comparison", elapsed))
        }
        if fronts["comparison"]:
            rank = (0, fronts["comparison"][2])
        else:
            rank = (1, fronts["first_step"][2] if fronts["first_step"] else math.inf)
        if best is None or rank < best[0]:
            best = (rank, nuclide, layers, fronts)
    _, nuclide, layers, fronts = best

    report = {"rock": None, "nuclide": nuclide, "apparent_diffusivity": None}
    advection = {"direction": "upward" if upward else "downward", "start": start}
    for key, front in fronts.items():
        if front is None:
            report[key] = advection[key] = None
            continue
        position, layer, width = front
        element = _largest_element(z, [position], width, layer["bottom"], layer["top"])
        diffusivity, velocity = layer["apparent_diffusivity"], layer["velocity"]
        report[key] = (width, element)
        report["rock"], report["apparent_diffusivity"] = layer["rock"], diffusivity
        advection[key] = {
            "z": position,
            "rock": layer["rock"],
            "apparent_diffusivity": diffusivity,
            "velocity": velocity,
            "grid_peclet": velocity * element / diffusivity if diffusivity else math.inf,
        }
    report["advection"] = advection

    report["numerical"] = None
    variances = steps and fronts["comparison"] and _numerical_widths(z, layers, start, upward, steps)
    if variances:
        velocity = advection["comparison"]["velocity"]
        report["numerical"] = {
            "diffusion": fronts["comparison"][2],
            "time_steps": velocity * math.sqrt(variances[0]),
            "mesh": velocity * math.sqrt(variances[1]),
        }
    return report


def _print_numerical_diffusion(reports):
    """Warn when numerical diffusion widens the advected front of the finest
    run more than diffusion does."""
    if not any(report.get("numerical") for report in reports.values()):
        if any(report["comparison"] for report in reports.values()):
            print("Numerical diffusion: not estimated, as the time stepping is adaptive.")
        return
    widths = list(reports.values())[-1].get("numerical")
    if not widths:
        return
    diffusion, from_steps, from_mesh = (widths[key] for key in ("diffusion", "time_steps", "mesh"))
    if max(from_steps, from_mesh) <= diffusion:
        return
    if from_steps >= from_mesh:
        message = (
            f"the time steps widen the front to {from_steps:.3g} m, more than diffusion "
            f"does ({diffusion:.3g} m): BackwardEuler adds numerical diffusion of about "
            "v^2 dt / 2. Smaller time steps narrow it, as sqrt(dt)"
        )
        if from_mesh > diffusion:
            message += f"; the mesh widens it too, to {from_mesh:.3g} m"
    else:
        message = (
            f"the mesh widens the front to {from_mesh:.3g} m, more than diffusion does "
            f"({diffusion:.3g} m): where the front is steep, FCT adds numerical "
            "diffusion of up to v h / 2. A finer mesh narrows it, as sqrt(h)"
        )
        if from_steps > diffusion:
            message += f"; the time steps widen it too, to {from_steps:.3g} m"
    print(
        f"WARNING: in the finest run {message}. The computed front is wider and lower "
        "than the real one, and the runs may agree on it."
    )


def _print_resolution_notes(reports):
    """Notes on the front in the finest of `reports` (`resolution` by run,
    in the order of the factors): a front that has left the domain and, with
    advection, numerical diffusion."""
    if not reports:
        return
    finest = list(reports.values())[-1]
    advection = finest.get("advection")
    if finest["comparison"] is None:
        if advection:
            exit_end = "top" if advection["direction"] == "upward" else "bottom"
            print(
                f"NOTE: the {finest['nuclide']} front has left the domain through the "
                f"{exit_end} by the comparison time, so the report cannot say how well "
                "the mesh resolved it: an earlier convergence.comparison_time_years "
                "compares the runs while it is inside."
            )
        return
    if not advection:
        return
    width = finest["comparison"][0]
    pe = advection["comparison"]["grid_peclet"]
    if finest["numerical"] is None and width > 0 and pe > MAX_GRID_PECLET:
        print(
            f"WARNING: grid Peclet number Pe = {pe:.3g} > {MAX_GRID_PECLET:g} at the "
            "front in the finest run at the comparison time: where the front is "
            "steep, FCT keeps the solution free of oscillations by adding numerical "
            "diffusion of up to v h / 2, more than D_a there, so the runs may agree "
            "on a front that the mesh smears."
        )
    _print_numerical_diffusion(reports)


def _solver_row(name, summary, problems):
    """One run's line of a study's solver table, with its problems below."""
    accepted, rejected = (
        "-" if summary[key] is None else summary[key]
        for key in ("accepted_steps", "rejected_steps")
    )
    row = f"{name:<24}{accepted:>10}{rejected:>10}{summary['max_iterations_used']:>12}"
    return "\n".join([row, *(f"  WARNING: {problem}" for problem in problems)])


def _print_solver_footer(runs, max_iter):
    """Close a study's solver table of `runs` ((name, summary, problems) per
    run): whether every run converged, and each distinct warning line."""
    if not runs:
        return
    failing = sum(1 for _, _, problems in runs if problems)
    if failing:
        print(
            f"WARNING: {failing} of {len(runs)} runs may not have converged (see "
            "above), so the differences between the runs may not come from the "
            "discretization alone."
        )
    else:
        print(
            f"Every run converged within the limit of {max_iter} Picard iterations, "
            "with no rejected step and no error line."
        )
    counts = Counter(line for _, summary, _ in runs for line in dict.fromkeys(summary["warning_lines"]))
    if counts:
        print("Warning lines in the logs (no sign of a failed run):")
        for line, count in list(counts.items())[:MAX_WARNING_LINES]:
            print(f"  {line} ({count} run{'s' if count > 1 else ''})")
        if len(counts) > MAX_WARNING_LINES:
            print(f"  ... and {len(counts) - MAX_WARNING_LINES} more")


def propose_factor(factors, errors, orders, tolerance):
    """(coarsest factor whose run, and every finer one, has an estimated
    error within `tolerance`, else the finest; {factor: largest estimated
    error over the nuclides}; the "a-b-c" triple p came from, or None).

    The error is e = d / (1 - (f/F)^p), from the difference d to the finest
    run F and p from the finest triple of `orders`; e = d without p, and
    e = inf for p <= 0.
    """
    finest = factors[-1]
    label = "-".join(str(factor) for factor in factors[-3:])
    order = orders.get(label)
    estimates = {}
    for factor, by_nuclide in errors.items():
        values = []
        for nuclide, difference in by_nuclide.items():
            if math.isnan(difference):  # the finest run is zero everywhere
                continue
            p = order.get(nuclide, math.nan) if order else math.nan
            if math.isnan(p):
                values.append(difference)
            elif p <= 0:
                values.append(math.inf)
            else:
                values.append(difference / (1.0 - (factor / finest) ** p))
        estimates[factor] = max(values, default=math.nan)
    proposed = finest
    for factor in sorted(estimates, reverse=True):
        if not estimates[factor] <= tolerance:
            break
        proposed = factor
    return proposed, estimates, label if order else None


def unsettled_orders(factors, orders):
    """(coarser triple, finest triple, {nuclide: (p_coarser, p_finest)}) for
    the nuclides whose observed orders differ by more than MAX_ORDER_SPREAD;
    None unless both triples have an order."""
    if len(factors) < 4:
        return None
    coarser, finest = (
        "-".join(str(factor) for factor in triple)
        for triple in (factors[-4:-1], factors[-3:])
    )
    if coarser not in orders or finest not in orders:
        return None
    apart = {}
    for nuclide, p_finest in orders[finest].items():
        p_coarser = orders[coarser].get(nuclide, math.nan)
        if math.isnan(p_finest) or math.isnan(p_coarser):  # a zero difference
            continue
        if abs(p_coarser - p_finest) > MAX_ORDER_SPREAD * abs(p_finest):
            apart[nuclide] = (p_coarser, p_finest)
    return coarser, finest, apart


def unresolved_front(report, study):
    """Why the finest run's `resolution` report leaves the front unresolved,
    with the remedy for `study` ("mesh" or "time"); None if resolved."""
    if not report or report["comparison"] is None:
        return None
    width, element = report["comparison"]
    if width == 0:
        return (
            "without diffusion the exact front is a step, which no run resolves, so "
            "the runs may agree on a front that numerical diffusion smears"
        )
    across = width / element
    if not across < MIN_ELEMENTS_ACROSS:
        return None
    if study == "mesh":
        return (
            f"the finest run has {across:.2g} elements across the front at the "
            f"comparison time, fewer than {MIN_ELEMENTS_ACROSS:g}, so the runs may "
            "agree without resolving it: add finer mesh factors"
        )
    return (
        f"every run uses the YAML's mesh, which has {across:.2g} elements across the "
        f"front at the comparison time, fewer than {MIN_ELEMENTS_ACROSS:g}, so the runs "
        "may agree without resolving it: rerun the check with a finer mesh in the YAML"
    )


def _print_estimates(
    name,
    factors,
    estimates,
    label,
    proposed,
    tolerance,
    orders,
    unresolved=None,
    comparison_years=None,
):
    """Print the estimated error of each run (`propose_factor`) and the
    verdict for the study `name`."""
    finest = factors[-1]
    when = f" at t = {comparison_years:.6g} yr" if comparison_years is not None else ""
    print(
        f"\nEstimated relative L2 error e_f of the concentration{when}, the largest "
        "over the nuclides,"
    )
    order = (orders.get(label) or {}) if label else {}
    if order:
        values = ", ".join(f"{p:.2f} ({nuclide})" for nuclide, p in order.items())
        print(
            f"extrapolated from the difference to the {finest}x run with the observed "
            f"order p = {values}:"
        )
        if any(p <= 0 for p in order.values()):
            print("p <= 0 means the runs do not converge: e_f is infinite (inf).")
    else:
        print(
            f"taken as the difference to the {finest}x run, which underestimates it "
            "(the observed order p needs three runs refined by a constant ratio, "
            "such as 1, 2, 4):"
        )
    print(f"{'factor':>8}{'e_f':>13}")
    for factor, estimate in estimates.items():
        print(f"{factor:>8}{estimate:>13.3e}")
    print(f"{finest:>8}{'reference':>13}")
    unsettled = unsettled_orders(factors, orders)
    if unsettled and unsettled[2]:
        coarser, finest_triple, apart = unsettled
        values = ", ".join(
            f"{nuclide}: {p_coarser:.2f} vs {p_finest:.2f}"
            for nuclide, (p_coarser, p_finest) in apart.items()
        )
        print(
            f"WARNING: {name}: the observed order p differs by more than "
            f"{MAX_ORDER_SPREAD:.0%} between the {coarser} and {finest_triple} runs "
            f"({values}). The runs may not be fine enough yet for the error to shrink "
            "at a steady rate, so the estimated errors are uncertain: add a finer "
            "factor and check that p settles."
        )
    if proposed == finest:
        message = (
            f"WARNING: {name}: no factor below {finest}x is within the relative discretization "
            f"tolerance {tolerance:g}. {finest}x is proposed, but it is unverified: add finer factors."
        )
        print(message + (f" Also, {unresolved}." if unresolved else ""))
    elif unresolved:
        print(
            f"WARNING: {name}: {proposed}x is the coarsest within the relative "
            f"discretization tolerance {tolerance:g}, but it is unverified: {unresolved}."
        )
    else:
        print(
            f"{name}: {proposed}x is the coarsest within the relative discretization "
            f"tolerance {tolerance:g}."
        )


class _Tee(io.TextIOBase):
    """Write to a stream and keep a copy, for the report file."""

    def __init__(self, stream):
        self.stream = stream
        self.copy = io.StringIO()

    def write(self, text):
        self.stream.write(text)
        return self.copy.write(text)

    def flush(self):
        self.stream.flush()


def run_refinement(
    output_directory,
    rock_data_folder_path,
    site_folder_path,
    geometry_folder_path,
    emitted_energy_folder_path,
    species_type_folder_path,
    sorption_data_folder_path,
    nuclide_water_diffusivity_folder_path,
    model_config_path,
    sampled_data_file_path=None,
    keep_vtu=False,
):
    """Check the YAML's discretization on the stiffest case within the
    uncertain parameters' bounds (the nominal values without
    `sampled_data_file_path`) and propose the coarsest one within the
    `relative_discretization_tolerance`. The arguments are as for
    `ogs_model`; the report goes to `output_directory/discretization_check.txt`.

    Returns a dict with "case", "stiffness", "mesh"/"time" ({factor:
    {nuclide: relative L2 difference to the finest run}}), "resolution",
    "unverified" and "proposal" (the factors and the proposed mesh_params).
    """
    databases = (
        GeometryData.from_folder(geometry_data_path=geometry_folder_path),
        RockData.from_folder(
            rock_data_folder=rock_data_folder_path, site_data_folder=site_folder_path
        ),
        NuclideData.from_yaml_files(
            emitted_energy_folder=emitted_energy_folder_path,
            species_type_folder=species_type_folder_path,
            sorption_data_folder=sorption_data_folder_path,
            nuclide_water_diffusivity_folder=nuclide_water_diffusivity_folder_path,
        ),
    )
    sim_config = SimulationConfig.from_yaml(filename=model_config_path)
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)

    console = _Tee(sys.stdout)
    try:
        with redirect_stdout(console):
            print(f"Discretization check of {model_config_path}")
            return _refine(
                output_directory,
                databases,
                sim_config,
                sampled_data_file_path,
                keep_vtu,
            )
    except Exception as error:
        console.copy.write(
            f"\nThe check stopped with {type(error).__name__}: {error}\n"
        )
        raise
    finally:
        (output_directory / REPORT_NAME).write_text(
            console.copy.getvalue(), encoding="utf-8"
        )


def _refine(output_directory, databases, sim_config, sampled_data_file_path, keep_vtu):
    geometry_database, rock_database, nuclide_database = databases
    settings = sim_config.convergence
    stepping = sim_config.sim_setup.timeloop.time_stepping
    comparison_years = settings.comparison_time_years
    if comparison_years is None:
        comparison_years = stepping.t_end / SECONDS_PER_YEAR
    elapsed = comparison_years * SECONDS_PER_YEAR - stepping.t_initial
    if elapsed <= 0:
        raise ValueError(
            f"convergence.comparison_time_years ({comparison_years}) must be after t_initial."
        )
    print(
        f"Relative discretization tolerance {settings.relative_discretization_tolerance:g}: "
        "the largest estimated relative L2 error of each study at "
        f"t = {comparison_years:.6g} yr."
    )

    case = None
    if sampled_data_file_path is None:
        stiffness = compute_stiffness(*databases, sim_config)
    else:
        uncertain_parameters = load_sampled_data(sampled_data_file_path)[
            "uncertain_parameters"
        ]
        case, stiffness = find_stiffest_case(
            uncertain_parameters, *databases, sim_config
        )
        apply_sample(0, case, *databases)

    print(
        "Case: "
        + ("stiffest within the bounds of the uncertain parameters." if case else "nominal values.")
    )

    source = sorted(CreateMesh1D.get_source_location(sim_config.source))
    # Refine from the YAML's create_meshes values, not the library defaults.
    base_mesh_params = {**default_mesh_params(), **sim_config.mesh_params}
    runs_directory = output_directory / "discretization_check"

    max_iter = sim_config.sim_setup.non_linear_solver.max_iter
    solver_runs = []  # (run name, check_solver_convergence summary, problems)

    def run(output_dir, mesh_params=None, time_refinement_factor=1):
        # A fresh copy per run: generate_ogsprj fills in source values.
        run_config = refine_time_stepping(sim_config, time_refinement_factor)
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        model = generate_ogsprj(
            output_dir=str(output_dir),
            geometry_database=geometry_database,
            rock_database=rock_database,
            nuclide_database=nuclide_database,
            sim_config=run_config,
            mesh_params=mesh_params or base_mesh_params,
        )
        logfile = Path(output_dir) / "out.log"
        with redirect_stdout(io.StringIO()):  # ogstools echoes the command
            process = model.run_model(logfile=logfile, write_logs=True)
        # run_model does not raise when OGS fails, it returns the process.
        if getattr(process, "returncode", 0):
            errors = check_solver_convergence(logfile)["error_lines"]
            raise RuntimeError(
                f"OGS failed in the refinement run {Path(output_dir).name} (exit code "
                f"{process.returncode}); its folder is kept: {output_dir}. "
                + " ".join(errors[:3])
                + " Other refinement factors, such as [1, 3, 9], may avoid it."
            )
        summary = check_solver_convergence(logfile)
        problems = solver_problems(summary, run_config.sim_setup.non_linear_solver.max_iter)
        solver_runs.append((Path(output_dir).name, summary, problems))
        print(_solver_row(*solver_runs[-1]))  # as each run ends: the progress
        return run_config, output_dir

    reports = {}

    def read(run_config, output_dir):
        field_results = read_vtu_field(
            vtu_file_path=str(output_dir),
            pvd_name=f"{run_config.project_name}.pvd",
            field_names=nuclide_database.nuclide_names,
            get_field_component_index=[0],
            sort_data=True,
            sort_by_index=2,
        )
        entries = field_results[nuclide_database.nuclide_names[0]]
        z = np.unique(
            [entry["z"] for entry in entries if entry["t"] == entries[0]["t"]]
        )
        report = resolution(
            z,
            stiffness,
            source,
            first_time_step(run_config),
            elapsed,
            steps=time_steps_until(run_config, elapsed),
        )
        if report:
            reports[Path(output_dir).name] = report
        return field_results

    common = {
        "run_simulation_fn": run,
        "read_results_fn": read,
        "nuclide_names": nuclide_database.nuclide_names,
        "output_root": runs_directory,
        "plot_time_years": comparison_years,
        "run_label": "stiffest" if case else "nominal",
        "cleanup": not keep_vtu,
        "shared_baseline": {},  # both studies' 1x run is the YAML's: run it once
        "verbose": False,  # the report prints its own summary of the runs
    }
    time_factors = settings.time_refinement_factors
    if time_factors and stepping.time_stepping_type != "FixedTimeStepping":
        print(
            f"\nTime-step refinement skipped: it needs FixedTimeStepping, got "
            f"'{stepping.time_stepping_type}'."
        )
        time_factors = []
    studies = {
        "mesh": (
            "Mesh",
            "Mesh refinement study: the mesh sizes divided by f, the YAML's time steps",
            settings.mesh_refinement_factors,
            lambda factors: run_mesh_refinement_study(
                base_mesh_params=base_mesh_params,
                mesh_refinement_factors=factors,
                refined_params=REFINED_MESH_PARAMS,
                **common,
            ),
        ),
        "time": (
            "Time steps",
            "Time-step refinement study: the time steps divided by f, the YAML's mesh",
            time_factors,
            lambda factors: run_time_refinement_study(
                time_refinement_factors=factors, **common
            ),
        ),
    }

    results = {"case": case, "stiffness": stiffness}
    proposed, estimated, unverified = {"mesh": 1, "time": 1}, {}, []
    for key, (name, title, factors, run_study) in studies.items():
        if not factors:
            continue
        print(f"\n{title} (f = {', '.join(str(factor) for factor in factors)}).")
        if common["shared_baseline"]:
            # Factors start at 1, so the first run of all is the mesh study's 1x.
            print(
                f"1x is the mesh study's run {solver_runs[0][0]}, which has the same "
                "mesh and time steps."
            )
        print(SOLVER_COLUMNS)
        before, first_run = list(reports), len(solver_runs)
        results[key], orders = run_study(factors)
        _print_solver_footer(solver_runs[first_run:], max_iter)
        study_reports = {
            run_name: report
            for run_name, report in reports.items()
            if run_name not in before
        }
        if before:  # 1x reused the previous study's first run
            study_reports = {before[0]: reports[before[0]], **study_reports}
        _print_resolution_notes(study_reports)
        proposed[key], estimates, label = propose_factor(
            factors, results[key], orders, settings.relative_discretization_tolerance
        )
        estimated[key] = estimates.get(proposed[key])
        # The runs come in the order of the factors, so the last is the finest.
        finest_report = list(study_reports.values())[-1] if study_reports else None
        unresolved = unresolved_front(finest_report, key)
        if proposed[key] == factors[-1] or unresolved:
            unverified.append(key)
        _print_estimates(
            name,
            factors,
            estimates,
            label,
            proposed[key],
            settings.relative_discretization_tolerance,
            orders,
            unresolved,
            comparison_years=comparison_years,
        )
    results["resolution"] = reports
    results["unverified"] = unverified
    if not keep_vtu:
        with suppress(OSError):  # only if empty
            runs_directory.rmdir()

    mesh_params = {
        key: value / proposed["mesh"] if key in REFINED_MESH_PARAMS else value
        for key, value in base_mesh_params.items()
    }
    results["proposal"] = {
        "mesh_refinement_factor": proposed["mesh"],
        "time_refinement_factor": proposed["time"],
        "mesh_params": mesh_params,
    }
    _print_proposal(sim_config, results["proposal"], estimated, unverified)
    return results


def _print_proposal(sim_config, proposal, estimated, unverified=()):
    def error_text(key):
        if key not in estimated:
            return "not checked"
        if estimated[key] is None:
            return "unverified"
        text = f"estimated error {estimated[key]:.2e}"
        return text + ", unverified" if key in unverified else text

    mesh_factor = proposal["mesh_refinement_factor"]
    time_factor = proposal["time_refinement_factor"]
    print("\nProposed discretization:")
    print(f"  mesh: {mesh_factor}x the YAML's ({error_text('mesh')})")
    print(f"  time steps: {time_factor}x the YAML's ({error_text('time')})")
    known = [
        estimated[key]
        for key in ("mesh", "time")
        if estimated.get(key) is not None and key not in unverified
    ]
    if len(known) == 2:
        print(f"  The two errors add up to about {sum(known):.2e}.")

    snippet = {}
    if mesh_factor != 1:
        snippet["create_meshes"] = {
            "enabled": True,
            **{key: proposal["mesh_params"][key] for key in REFINED_MESH_PARAMS},
        }
    if time_factor != 1:
        refined = refine_time_stepping(sim_config, time_factor).sim_setup.timeloop
        snippet["sim_setup"] = {
            "timeloop": {
                "processes": {
                    "time_stepping": {
                        "time_step": refined.time_stepping.time_steps,
                        "repeat": refined.time_stepping.repeats,
                    }
                },
                "output": {"each_steps": refined.output.each_steps},
            }
        }
    if snippet:
        print("\nIn the YAML:\n")
        print(yaml.safe_dump(snippet, sort_keys=False).rstrip())
    elif unverified:
        print(
            "\nThe proposal keeps the YAML's discretization, but it is unverified "
            "(see the warnings above)."
        )
    elif estimated:
        print(
            "\nThe YAML's discretization is within the relative discretization tolerance "
            "(coarser ones were not tested)."
        )
    if sim_config.convergence.use_proposed_discretization:
        print(
            "\nuse_proposed_discretization is true: the model runs use the proposed discretization"
            + (", although it is unverified." if unverified else ".")
        )
    else:
        print(
            "\nuse_proposed_discretization is false: the model runs use the YAML's "
            "discretization."
        )

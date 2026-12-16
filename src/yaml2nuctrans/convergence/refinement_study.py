import inspect
import math
import shutil
from pathlib import Path

import numpy as np

from yaml2nuctrans.convergence.solver_log import print_solver_convergence
from yaml2nuctrans.meshing.mesh_1d import CreateMesh1D

SECONDS_PER_YEAR = 31557600.0  # Julian year, this project's convention


def _profile_on_z(field_results, nuclide_name, target_time_s):
    """(z, values, time_s) at the output time closest to `target_time_s`,
    sorted by z. `field_results` is as returned by `read_vtu_field`."""
    entries = field_results[nuclide_name]
    time_s = min(
        {entry["t"] for entry in entries}, key=lambda t: abs(t - target_time_s)
    )
    nodes = sorted(
        (entry["z"], entry["val"]) for entry in entries if entry["t"] == time_s
    )
    z, values = (np.array(column, dtype=float) for column in zip(*nodes))
    return z, values, time_s


def extract_profile_at_time(field_results, nuclide_name, source_loc, target_time_s):
    """(distances from `source_loc`, values, time_s) at the output time
    closest to `target_time_s`, sorted by distance."""
    z, values, time_s = _profile_on_z(field_results, nuclide_name, target_time_s)
    distances = np.abs(z - source_loc)
    order = np.argsort(distances, kind="stable")
    return distances[order], values[order], time_s


def compute_l2_errors(
    nuclide_names,
    source_loc,
    analytical_x,
    analytical_time_years,
    analytical_concentrations,
    ogs_field_results,
    plot_time_years,
    verbose=True,
):
    """Relative L2 error {nuclide: error} of OGS against a reference solution
    at `plot_time_years`, with the OGS profile interpolated onto the
    reference's distance grid `analytical_x`. `analytical_concentrations`
    has the shape (n_times, n_nuclides, n_x)."""
    time_index = int(
        np.argmin(np.abs(np.array(analytical_time_years) - plot_time_years))
    )
    if verbose:
        print(
            f"\nL2 error (OGS vs. analytical) at t = "
            f"{analytical_time_years[time_index]:.0f} yr:"
        )
        print(f"{'Nuclide':<10}{'L2 error':>16}{'Relative L2':>16}")

    relative_l2_errors = {}
    for nuclide_index, nuclide_name in enumerate(nuclide_names):
        analytical_profile = analytical_concentrations[time_index, nuclide_index, :]
        ogs_distances, ogs_concentrations, _ = extract_profile_at_time(
            ogs_field_results,
            nuclide_name,
            source_loc=source_loc,
            target_time_s=plot_time_years * SECONDS_PER_YEAR,
        )
        ogs_on_analytical_grid = np.interp(
            analytical_x, ogs_distances, ogs_concentrations
        )
        l2_error = np.linalg.norm(ogs_on_analytical_grid - analytical_profile)
        analytical_norm = np.linalg.norm(analytical_profile)
        relative_l2_errors[nuclide_name] = (
            l2_error / analytical_norm if analytical_norm > 0 else np.nan
        )
        if verbose:
            print(
                f"{nuclide_name:<10}{l2_error:>16.6e}"
                f"{relative_l2_errors[nuclide_name]:>16.6e}"
            )
    return relative_l2_errors


def _print_errors_row(label, nuclide_names, relative_l2_errors):
    print(
        f"{label:>8}"
        + "".join(f"{relative_l2_errors[name]:>12.3e}" for name in nuclide_names)
    )


def _l2_norm(values, z):
    # Integrate over z (trapezoidal rule), so the dense mesh near the source
    # does not dominate the norm.
    squared = values**2
    return math.sqrt(np.sum(0.5 * (squared[1:] + squared[:-1]) * np.diff(z)))


def _relative_difference(profile, reference):
    """Relative L2 difference of a (z, values, time_s) profile to a reference
    profile, on the reference's nodes."""
    z, values, time_s = profile
    z_reference, reference_values, reference_time_s = reference
    if not math.isclose(time_s, reference_time_s, rel_tol=1e-6):
        raise ValueError(
            "The runs have no common output time: closest to the requested "
            f"time are {time_s / SECONDS_PER_YEAR:.6g} yr and "
            f"{reference_time_s / SECONDS_PER_YEAR:.6g} yr. Refined runs must "
            "keep the same output times."
        )
    norm = _l2_norm(reference_values, z_reference)
    if norm == 0:
        return math.nan
    # Linear interpolation is exact between the nodes of linear elements.
    difference = np.interp(z_reference, z, values) - reference_values
    return _l2_norm(difference, z_reference) / norm


def _compare_with_finest(title, profiles, nuclide_names, verbose=True):
    """Relative L2 difference of every run of `profiles` ({factor: {nuclide:
    (z, values, time_s)}}) to the finest one, {factor: {nuclide: d}}, and
    the observed orders, {"a-b-c": {nuclide: p}}."""
    factors = sorted(profiles)
    finest = factors[-1]

    def difference(factor, reference):
        return {
            name: _relative_difference(
                profiles[factor][name], profiles[reference][name]
            )
            for name in nuclide_names
        }

    errors_by_factor = {factor: difference(factor, finest) for factor in factors[:-1]}

    # Observed order from three runs refined by a constant ratio r:
    # p = ln(d_coarse / d_fine) / ln(r), with d the difference between
    # neighbouring runs; differences to the finest run would bias p upward.
    neighbours = {
        coarse: difference(coarse, fine) for coarse, fine in zip(factors, factors[1:])
    }
    orders = {}
    for a, b, c in zip(factors, factors[1:], factors[2:]):
        if b * b != a * c:
            continue
        orders[f"{a}-{b}-{c}"] = {
            name: (
                math.log(neighbours[a][name] / neighbours[b][name]) / math.log(b / a)
                if neighbours[a][name] > 0 and neighbours[b][name] > 0
                else math.nan
            )
            for name in nuclide_names
        }

    if not verbose:
        return errors_by_factor, orders
    time_years = profiles[finest][nuclide_names[0]][2] / SECONDS_PER_YEAR
    print(
        f"\n{title} (OGS vs. finest run ({finest}x), relative L2 difference "
        f"at t = {time_years:.6g} yr):"
    )
    print(f"{'factor':>8}" + "".join(f"{name:>12}" for name in nuclide_names))
    for factor, errors in errors_by_factor.items():
        _print_errors_row(factor, nuclide_names, errors)
    if orders:
        print("Observed order p (from neighbouring runs):")
        for label, order in orders.items():
            print(
                f"{label:>8}"
                + "".join(f"{order[name]:>12.2f}" for name in nuclide_names)
            )
    return errors_by_factor, orders


def _run_study(
    title,
    runs,
    run_simulation_fn,
    read_results_fn,
    nuclide_names,
    source_loc,
    analytical,
    output_root,
    plot_time_years,
    cleanup,
    shared_baseline=None,
    verbose=True,
):
    """Run every refinement of `runs` ({factor: (run_simulation_fn keyword
    arguments, run directory name)}) and compare it with the `analytical`
    (x, time_years, concentrations) solution or, when all three are None,
    with the finest run. Returns (errors, orders) as `_compare_with_finest`;
    against an analytical solution, errors for every factor and no orders."""
    if output_root is None or plot_time_years is None:
        raise TypeError("output_root and plot_time_years are required.")
    given = [value is not None for value in analytical]
    if any(given) and not all(given):
        raise ValueError(
            "Give all of analytical_x, analytical_time_years and "
            "analytical_concentrations, or none to compare against the finest run."
        )
    against_finest = not any(given)
    if against_finest and len(runs) < 2:
        raise ValueError(
            "Comparing against the finest run needs at least two refinement factors."
        )
    if not against_finest and source_loc is None:
        raise ValueError(
            "source_loc is required to compare against an analytical solution."
        )

    if not against_finest and verbose:
        print(f"\n{title} (OGS vs. analytical, relative L2 error):")
        print(f"{'factor':>8}" + "".join(f"{name:>12}" for name in nuclide_names))

    errors_by_factor = {}
    profiles = {}
    for factor, (run_kwargs, run_name) in runs.items():
        if factor == 1 and shared_baseline:
            if verbose:
                print(
                    f"\n{title}, 1x: reusing the other study's 1x run, which has the "
                    "same mesh and time steps."
                )
            ogs_field_results = shared_baseline["field_results"]
        else:
            run_output_dir = Path(output_root) / run_name
            sim_config, output_dir = run_simulation_fn(
                **run_kwargs, output_dir=run_output_dir
            )
            if verbose:
                print_solver_convergence(
                    Path(output_dir) / "out.log",
                    max_iter_allowed=sim_config.sim_setup.non_linear_solver.max_iter,
                )
            ogs_field_results = read_results_fn(sim_config, output_dir)
            if cleanup:
                shutil.rmtree(run_output_dir, ignore_errors=True)
            if factor == 1 and shared_baseline is not None:
                shared_baseline["field_results"] = ogs_field_results

        if against_finest:
            # Keep only the compared profiles, not every output time.
            profiles[factor] = {
                name: _profile_on_z(
                    ogs_field_results, name, plot_time_years * SECONDS_PER_YEAR
                )
                for name in nuclide_names
            }
        else:
            analytical_x, analytical_time_years, analytical_concentrations = analytical
            errors_by_factor[factor] = compute_l2_errors(
                nuclide_names=nuclide_names,
                source_loc=source_loc,
                analytical_x=analytical_x,
                analytical_time_years=analytical_time_years,
                analytical_concentrations=analytical_concentrations,
                ogs_field_results=ogs_field_results,
                plot_time_years=plot_time_years,
            )
            if verbose:
                _print_errors_row(factor, nuclide_names, errors_by_factor[factor])

    if against_finest:
        return _compare_with_finest(title, profiles, nuclide_names, verbose)
    return errors_by_factor, {}


def run_time_refinement_study(
    run_simulation_fn,
    read_results_fn,
    nuclide_names,
    source_loc=None,
    analytical_x=None,
    analytical_time_years=None,
    analytical_concentrations=None,
    output_root=None,
    plot_time_years=None,
    time_refinement_factors=(1, 2, 4),
    run_label="ogs_run",
    cleanup=True,
    shared_baseline=None,
    verbose=True,
):
    """Rerun an OGS simulation with the time steps divided by each factor,
    on the same mesh and with the same output times.

    `run_simulation_fn(time_refinement_factor, output_dir)` builds and runs
    one refinement and returns (sim_config, output_dir);
    `read_results_fn(sim_config, output_dir)` reads its field results. Each
    run goes to `output_root/{run_label}_refine_{factor}x`, deleted after
    reading with `cleanup`. The runs are compared at `plot_time_years` with
    the analytical solution, if given, else with the finest run. Pass the
    same empty dict as `shared_baseline` to the mesh and the time study to
    run their common 1x run only once.

    Returns:
        (errors, orders): {factor: {nuclide: relative L2 error}} and
        {"a-b-c": {nuclide: observed order p}}; see `_run_study`.
    """
    runs = {
        factor: ({"time_refinement_factor": factor}, f"{run_label}_refine_{factor}x")
        for factor in time_refinement_factors
    }
    return _run_study(
        "Time-step refinement study",
        runs,
        run_simulation_fn,
        read_results_fn,
        nuclide_names,
        source_loc,
        (analytical_x, analytical_time_years, analytical_concentrations),
        output_root,
        plot_time_years,
        cleanup,
        shared_baseline,
        verbose,
    )


def default_mesh_params():
    """`CreateMesh1D.generate_1d_meshes`'s own default mesh parameters."""
    signature = inspect.signature(CreateMesh1D.generate_1d_meshes)
    keys = (
        "dz_min",
        "dz_max",
        "growth_rate",
        "mz_min",
        "mz_max",
        "control_start2source",
        "control_end2source",
    )
    return {key: signature.parameters[key].default for key in keys}


def run_mesh_refinement_study(
    run_simulation_fn,
    read_results_fn,
    nuclide_names,
    source_loc=None,
    analytical_x=None,
    analytical_time_years=None,
    analytical_concentrations=None,
    output_root=None,
    plot_time_years=None,
    base_mesh_params=None,
    mesh_refinement_factors=(1, 2, 4),
    run_label="ogs_run",
    cleanup=True,
    refined_params=("dz_min", "mz_min"),
    shared_baseline=None,
    verbose=True,
):
    """Rerun an OGS simulation with the `refined_params` of `base_mesh_params`
    (default: `default_mesh_params()`) divided by each factor, with the same
    time steps. `run_simulation_fn(mesh_params, output_dir)` runs one
    refinement, in `output_root/{run_label}_mesh_{factor}x`; the rest is as
    in `run_time_refinement_study`.

    The default `refined_params` refine only around the source; pass
    ("dz_min", "dz_max", "mz_min", "mz_max") to refine the whole mesh.
    """
    base_mesh_params = base_mesh_params or default_mesh_params()
    runs = {}
    for factor in mesh_refinement_factors:
        mesh_params = dict(base_mesh_params)
        for key in refined_params:
            mesh_params[key] = base_mesh_params[key] / factor
        runs[factor] = ({"mesh_params": mesh_params}, f"{run_label}_mesh_{factor}x")
    return _run_study(
        "Mesh refinement study",
        runs,
        run_simulation_fn,
        read_results_fn,
        nuclide_names,
        source_loc,
        (analytical_x, analytical_time_years, analytical_concentrations),
        output_root,
        plot_time_years,
        cleanup,
        shared_baseline,
        verbose,
    )

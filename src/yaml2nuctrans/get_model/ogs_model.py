import shutil
from pathlib import Path
from joblib import Parallel, delayed
from tqdm import tqdm
import argparse
import os
import sys
import warnings

from yaml2nuctrans.primary_parameters.rock_database import RockData
from yaml2nuctrans.primary_parameters.nuclide_database import NuclideData
from yaml2nuctrans.config.ogs_sim_config import RefinementFactorWarning, SimulationConfig
from yaml2nuctrans.primary_parameters.geometry import GeometryData, Units1D
from yaml2nuctrans.ogs_parameters.medium_ids import MediumIds
from yaml2nuctrans.ogs_parameters.medium_properties import MediumProperties
from yaml2nuctrans.read_results.read_ogs_model_results import (
    read_vtu_field,
    read_sim_results,
    build_result_template,
    merge_sample_results,
    save_results_to_hdf5,
    sort_results,
    ALL_DISCHARGE_QOIS,
)
from yaml2nuctrans.post_processing.repository_discharge import (
    compute_zone_substance_amounts,
    compute_ewg_discharge,
    ewg_zones_from_host_rock,
    DOMAIN_ZONE,
    HOST_ROCK_ZONE,
)
from yaml2nuctrans.config.generate_ogs_prj import generate_ogsprj
from yaml2nuctrans.convergence.run_refinement import refine_time_stepping, run_refinement
from yaml2nuctrans.convergence.solver_log import solver_convergence_report
from yaml2nuctrans.sampling.apply_sampled_data import (
    count_samples,
    load_sampled_data,
    apply_sample,
)

SOLVER_REPORT_NAME = "solver_convergence.txt"


def _discretized(sim_config, proposal):
    """Return (sim_config, mesh_params) for a run: the YAML's
    discretization, or the proposed one of the discretization check."""
    if proposal is None:
        return sim_config, None
    return (
        refine_time_stepping(sim_config, proposal["time_refinement_factor"]),
        proposal["mesh_params"],
    )


def _solver_report(output_dir, sim_config, name):
    """(name, text, healthy) from `solver_convergence_report` of a run if
    the YAML asks for it, else None."""
    if not sim_config.convergence.print_solver_convergence:
        return None
    text, healthy = solver_convergence_report(
        Path(output_dir) / "out.log",
        max_iter_allowed=sim_config.sim_setup.non_linear_solver.max_iter,
        name=name,
    )
    return name, text, healthy


def _write_solver_reports(output_directory, reports):
    """Write the runs' solver summaries to `solver_convergence.txt`."""
    if not reports:
        return
    flagged = [name for name, _, healthy in reports if not healthy]
    if flagged:
        header = f"{len(reports)} run(s); check {len(flagged)}: {', '.join(flagged)}."
    else:
        header = (
            f"{len(reports)} run(s), all finished with no rejected step, no step at the "
            "iteration limit and no error line."
        )
    Path(output_directory).mkdir(parents=True, exist_ok=True)
    (Path(output_directory) / SOLVER_REPORT_NAME).write_text(
        header + "\n\n" + "\n\n".join(text for _, text, _ in reports) + "\n", encoding="utf-8"
    )


def _compute_discharge_results(
    sample_output_dir, sim_config, rock_database, geometry_database, nuclide_database
) -> dict:
    """Compute the ewg-discharge QoIs, if any were requested.

    Returns:
        dict: `{}` if `quantity_of_interests` requests none of
        `ALL_DISCHARGE_QOIS`; otherwise the QoI dict to merge into
        `qoi_results`/`results`.
    """
    requested_qois = set(sim_config.quantity_of_interests)
    requested_discharge_qois = requested_qois & ALL_DISCHARGE_QOIS
    if not requested_discharge_qois:
        return {}

    if sim_config.repository_discharge is None:
        raise ValueError(
            "quantity_of_interests requests an ewg-discharge QoI "
            f"({sorted(requested_discharge_qois)}) "
        )

    source_concentration = sim_config.initial_condition_nuclide.source_concentration
    if source_concentration is None:
        raise ValueError(
            "`initial_condition_nuclide.source_concentration` (which "
            "carries `area_repository`) is not set in the YAML config."
        )

    units = Units1D.from_geometry_data(geometry_database)
    medium_ids = MediumIds.create_ids(sim_config=sim_config, units=units)
    medium_properties = MediumProperties.from_rock_data(rock_data=rock_database)
    porosity_by_material_id = {
        int(medium_id): medium_properties.get(rock_name).porosity.value
        for medium_id, rock_name in medium_ids.by_id.items()
    }

    domain_mesh, zones = ewg_zones_from_host_rock(
        domain_mesh=Path(sample_output_dir) / f"{sim_config.meshes.domain}.vtu",
        host_rock=sim_config.repository_discharge.host_rock,
        medium_ids=medium_ids,
    )
    substance_amounts = compute_zone_substance_amounts(
        result_pvd_path=Path(sample_output_dir) / f"{sim_config.project_name}.pvd",
        domain_mesh=domain_mesh,
        nuclide_names=nuclide_database.nuclide_names,
        porosity_by_material_id=porosity_by_material_id,
        area_repository=source_concentration.area_repository,
        zones=zones,
    )

    return compute_ewg_discharge(
        substance_amounts,
        domain_zone=DOMAIN_ZONE,
        host_rock_zone=HOST_ROCK_ZONE,
        fields=tuple(requested_discharge_qois),
        decay_chain=nuclide_database.nuclide_names,
        decay=sim_config.process_options.decay,
        fraction_type=sim_config.repository_discharge.fraction_type,
    )


def _run_single_sample_worker(
    i,
    output_directory,
    rock_data_folder_path,
    site_folder_path,
    geometry_folder_path,
    emitted_energy_folder_path,
    species_type_folder_path,
    sorption_data_folder_path,
    nuclide_water_diffusivity_folder_path,
    model_config_path,
    uncertain_parameters,
    get_field_component_index,
    sort_by_index,
    keep_vtu=False,
    proposal=None,
):
    """
    Run one ensemble sample i, with the YAML's discretization or the
    discretization check's `proposal`.

    Returns:
        tuple: (QoI results, `_solver_report` of the run or None).
    """

    # load input data (per sample, so no pickling required)
    rock_database = RockData.from_folder(
        rock_data_folder=rock_data_folder_path,
        site_data_folder=site_folder_path,
    )
    nuclide_database = NuclideData.from_yaml_files(
        emitted_energy_folder=emitted_energy_folder_path,
        species_type_folder=species_type_folder_path,
        sorption_data_folder=sorption_data_folder_path,
        nuclide_water_diffusivity_folder=nuclide_water_diffusivity_folder_path,
    )
    with warnings.catch_warnings():  # ogs_model has warned once already
        warnings.simplefilter("ignore", RefinementFactorWarning)
        sim_config = SimulationConfig.from_yaml(filename=model_config_path)
    geometry_database = GeometryData.from_folder(
        geometry_data_path=geometry_folder_path
    )

    # apply sampled parameters for this sample
    apply_sample(
        i=i,
        uncertain_parameters=uncertain_parameters,
        geometry_database=geometry_database,
        rock_database=rock_database,
        nuclide_database=nuclide_database,
    )

    # separate output folder per sample so results are not overwritten
    sample_name = f"sample_{i:04d}"
    sample_output_dir = str(Path(output_directory) / sample_name)

    sim_config, mesh_params = _discretized(sim_config, proposal)
    model_for_run = generate_ogsprj(
        output_dir=sample_output_dir,
        geometry_database=geometry_database,
        rock_database=rock_database,
        nuclide_database=nuclide_database,
        sim_config=sim_config,
        mesh_params=mesh_params,
    )
    model_for_run.run_model(
        logfile=Path(sample_output_dir) / "out.log", write_logs=True
    )
    solver_report = _solver_report(sample_output_dir, sim_config, sample_name)

    # read QoI results for this sample
    qoi_results = read_sim_results(
        sample_output_dir,
        sim_config,
        nuclide_database,
        get_field_component_index,
        sort_by_index,
    )
    qoi_results.update(
        _compute_discharge_results(
            sample_output_dir,
            sim_config,
            rock_database,
            geometry_database,
            nuclide_database,
        )
    )

    # delete the sample's output folder
    if not keep_vtu:
        shutil.rmtree(sample_output_dir, ignore_errors=True)

    return qoi_results, solver_report


def ogs_model(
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
    get_field_component_index=[0, 1, 2],
    sort_by_index=2,
    run_mode="ensemble",
    parallel=True,
    n_jobs=-1,
    keep_vtu=False,
    **kwargs,
):

    # load input data for single-run mode
    rock_database = RockData.from_folder(
        rock_data_folder=rock_data_folder_path,
        site_data_folder=site_folder_path,
    )
    nuclide_database = NuclideData.from_yaml_files(
        emitted_energy_folder=emitted_energy_folder_path,
        species_type_folder=species_type_folder_path,
        sorption_data_folder=sorption_data_folder_path,
        nuclide_water_diffusivity_folder=nuclide_water_diffusivity_folder_path,
    )

    sim_config = SimulationConfig.from_yaml(filename=model_config_path)
    geometry_database = GeometryData.from_folder(
        geometry_data_path=geometry_folder_path
    )

    if run_mode not in ("single", "ensemble"):
        raise ValueError(f"Invalid run mode: {run_mode}. Must be 'single' or 'ensemble'.")

    # Discretization check on the stiffest case (ensemble) or the nominal
    # values (single run), before the model runs.
    settings = sim_config.convergence
    proposal = None
    if settings.check_discretization or settings.use_proposed_discretization:
        check = run_refinement(
            output_directory=output_directory,
            rock_data_folder_path=rock_data_folder_path,
            site_folder_path=site_folder_path,
            geometry_folder_path=geometry_folder_path,
            emitted_energy_folder_path=emitted_energy_folder_path,
            species_type_folder_path=species_type_folder_path,
            sorption_data_folder_path=sorption_data_folder_path,
            nuclide_water_diffusivity_folder_path=nuclide_water_diffusivity_folder_path,
            model_config_path=model_config_path,
            sampled_data_file_path=(
                sampled_data_file_path if run_mode == "ensemble" else None
            ),
            keep_vtu=keep_vtu,
        )
        if settings.use_proposed_discretization:
            proposal = check["proposal"]

    if run_mode == "single":
        # run ogs simulation
        output_dir = str(Path(output_directory) / "single_best_estimate")
        run_config, mesh_params = _discretized(sim_config, proposal)
        model_for_run = generate_ogsprj(
            output_dir=output_dir,
            geometry_database=geometry_database,
            rock_database=rock_database,
            nuclide_database=nuclide_database,
            sim_config=run_config,
            mesh_params=mesh_params,
        )
        model_for_run.run_model(logfile=Path(output_dir) / "out.log", write_logs=True)
        solver_report = _solver_report(output_dir, run_config, "single_best_estimate")
        _write_solver_reports(output_directory, [solver_report] if solver_report else [])
        results = read_sim_results(
            output_dir,
            run_config,
            nuclide_database,
            get_field_component_index,
            sort_by_index,
        )
        results.update(
            _compute_discharge_results(
                output_dir,
                run_config,
                rock_database,
                geometry_database,
                nuclide_database,
            )
        )
        if not keep_vtu:
            shutil.rmtree(output_dir, ignore_errors=True)
        return sort_results(results, get_field_component_index, sort_by_index)

    # load samples
    sampled_data = load_sampled_data(sampled_data_file_path)
    uncertain_parameters = sampled_data["uncertain_parameters"]
    n_samples = count_samples(uncertain_parameters)

    all_run_results = build_result_template(sim_config, nuclide_database)

    worker_args = (
        output_directory,
        rock_data_folder_path,
        site_folder_path,
        geometry_folder_path,
        emitted_energy_folder_path,
        species_type_folder_path,
        sorption_data_folder_path,
        nuclide_water_diffusivity_folder_path,
        model_config_path,
        uncertain_parameters,
        get_field_component_index,
        sort_by_index,
        keep_vtu,
        proposal,
    )
    if parallel:
        # parallel ensemble run
        runs = Parallel(n_jobs=n_jobs, return_as="generator")(
            delayed(_run_single_sample_worker)(i, *worker_args) for i in range(n_samples)
        )
    else:
        # sequential ensemble run; each sample loads its own inputs, so no
        # sample sees values another one filled in
        runs = (_run_single_sample_worker(i, *worker_args) for i in range(n_samples))

    # wrap the runs with tqdm to track completed samples
    solver_reports = []
    for i, (qoi_results, solver_report) in enumerate(
        tqdm(runs, total=n_samples, desc="OGS samples", unit="sample")
    ):
        all_run_results = merge_sample_results(
            all_run_results, qoi_results, sample_index=i
        )
        if solver_report:
            solver_reports.append(solver_report)
    _write_solver_reports(output_directory, solver_reports)

    return sort_results(all_run_results, get_field_component_index, sort_by_index)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run OGS model (single or ensemble) from YAML/folder inputs.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--output_directory",
        required=True,
        help="Directory where model outputs are written.",
    )
    parser.add_argument(
        "--rock_data_folder_path", required=True, help="Folder with rock property data."
    )
    parser.add_argument(
        "--site_folder_path", required=True, help="Folder with site-specific data."
    )
    parser.add_argument(
        "--geometry_folder_path",
        required=True,
        help="Folder with geometry data (rock interfaces etc.).",
    )
    parser.add_argument(
        "--emitted_energy_folder_path",
        required=True,
        help="Folder with nuclide emitted energy data.",
    )
    parser.add_argument(
        "--species_type_folder_path",
        required=True,
        help="Folder with nuclide species type data.",
    )
    parser.add_argument(
        "--sorption_data_folder_path",
        required=True,
        help="Folder with nuclide sorption coefficient data.",
    )
    parser.add_argument(
        "--nuclide_water_diffusivity_folder_path",
        required=True,
        help="Folder with nuclide water diffusivity data.",
    )
    parser.add_argument(
        "--model_config_path",
        required=True,
        help="Path to the YAML simulation config file.",
    )

    parser.add_argument(
        "--sampled_data_file_path",
        default=None,
        help="HDF5 file with sampled uncertain parameters (required for ensemble mode).",
    )
    parser.add_argument(
        "--get_field_component_index",
        default="[0, 1, 2]",
        help="Which vector components of the fields to extract (e.g. [2] or [0, 2] or [0, 1, 2].",
    )
    parser.add_argument(
        "--sort_by_index",
        type=int,
        default=2,
        help="Coordinate index used to sort the results (0=x, 1=y, 2=z).",
    )
    parser.add_argument(
        "--run_mode",
        default="ensemble",
        help="Run mode: 'single' for single best estimate, 'ensemble' for ensemble run with sampled parameters.",
    )
    parser.add_argument(
        "--parallel",
        default="True",
        help="Run ensemble samples in parallel using joblib.",
    )
    parser.add_argument(
        "--n_jobs",
        type=int,
        default=-1,
        help="Number of parallel worker processes (-1 = all CPUs). Only used with --parallel.",
    )
    parser.add_argument(
        "--keep_vtu",
        default="False",
        help="Keep per-sample output folders (VTU/PVD files) after reading results. "
        "By default they are deleted once results are written into Python dictionary.",
    )
    parser.add_argument(
        "--path_to_save_results_hdf5_file",
        default=None,
        help="Path to save the results dictionary to a HDF5 file.",
    )
    parser.add_argument(
        "--save_sampled_data",
        default="True",
        help="Whether to save the sampled data into the HDF5 results file. "
        "By default it is saved together with the simulationresults.",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    results = ogs_model(
        output_directory=args.output_directory,
        rock_data_folder_path=args.rock_data_folder_path,
        site_folder_path=args.site_folder_path,
        geometry_folder_path=args.geometry_folder_path,
        emitted_energy_folder_path=args.emitted_energy_folder_path,
        species_type_folder_path=args.species_type_folder_path,
        sorption_data_folder_path=args.sorption_data_folder_path,
        nuclide_water_diffusivity_folder_path=args.nuclide_water_diffusivity_folder_path,
        model_config_path=args.model_config_path,
        sampled_data_file_path=args.sampled_data_file_path,
        get_field_component_index=eval(args.get_field_component_index),
        sort_by_index=args.sort_by_index,
        run_mode=args.run_mode,
        parallel=eval(args.parallel),
        n_jobs=args.n_jobs,
        keep_vtu=eval(args.keep_vtu),
    )

    output_dir = Path(args.output_directory)

    output_dir.mkdir(parents=True, exist_ok=True)

    # save results into one HDF5 file.
    sampled_data = None
    save_sampled_data = eval(args.save_sampled_data)

    if args.run_mode == "ensemble":
        sampled_data_file_path = args.sampled_data_file_path
        if save_sampled_data:
            save_results_name = (
                output_dir
                / f"ensemble_results_with_{Path(sampled_data_file_path).stem}.h5"
            )
            sampled_data = load_sampled_data(sampled_data_file_path)
        else:
            save_results_name = (
                output_dir
                / f"ensemble_results_using_{Path(sampled_data_file_path).stem}.h5"
            )
    elif args.run_mode == "single":
        save_results_name = output_dir / f"single_best_estimate_results.h5"
    else:
        raise ValueError(
            f"Invalid run mode: {args.run_mode}. Must be 'single' or 'ensemble'."
        )

    path_to_save_results = args.path_to_save_results_hdf5_file
    if (path_to_save_results is not None) and (path_to_save_results != "default"):
        save_results_name = Path(path_to_save_results)
        save_results_name.parent.mkdir(parents=True, exist_ok=True)

    save_results_to_hdf5(
        results,
        save_results_name,
        sampled_data=sampled_data,
        save_sampled_data=save_sampled_data,
    )


if __name__ == "__main__":
    main()

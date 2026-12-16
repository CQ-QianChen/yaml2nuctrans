import warnings
from dataclasses import dataclass, field
from pathlib import Path

import yaml

Coordinate1D = float
Coordinate2D = tuple[float, float]
Coordinate3D = tuple[float, float, float]


@dataclass
class PointSource1D:
    """Store source geometry and location information.

    Attributes:
        loc (float): Source coordinate along the one-dimensional axis.
    """

    source_type: str
    loc: Coordinate1D


@dataclass
class LineSource1D:
    """Store source geometry and location information.

    Attributes:
        source_type (str): Source geometry type, for example "line".
        start_loc (float): Upper edge of the source interval (the larger
            z; z points up).
        end_loc (float): Lower edge of the source interval.

    Raises:
        ValueError: If start_loc < end_loc.
    """

    source_type: str
    start_loc: Coordinate1D
    end_loc: Coordinate1D

    def __post_init__(self):
        if self.start_loc < self.end_loc:
            raise ValueError(
                f"source.start_loc ({self.start_loc}) is below source.end_loc "
                f"({self.end_loc}): start_loc is the upper edge of the line source "
                "and end_loc the lower one (z points up), so start_loc >= end_loc."
            )


@dataclass
class PointSource2D:
    loc: Coordinate2D


@dataclass
class LineSource2D:
    start_loc: Coordinate2D
    end_loc: Coordinate2D


@dataclass
class SurfaceSource2D:
    """A 2D source region represented by polygon vertices."""

    vertices: list[Coordinate2D]


@dataclass
class PointSource3D:
    loc: Coordinate3D


@dataclass
class LineSource3D:
    start: Coordinate3D
    end: Coordinate3D


@dataclass
class SurfaceSource3D:
    """A 3D surface represented by three or more vertices."""

    vertices: list[Coordinate3D]


@dataclass
class VolumeSource3D:
    """A 3D volume, initially represented as an axis-aligned box."""

    min_corner: Coordinate3D
    max_corner: Coordinate3D


@dataclass
class Meshes:
    dimension: int
    domain: str
    top: str
    bottom: str
    reactive_domain: str


@dataclass
class SourceConcentrationSpec:
    """Store per-nuclide inventories for a repository source, to be
    resolved into FEM initial-condition values.

    Attributes:
        inventory_mol (list[float]): Per-nuclide inventory in moles,
            parent first, matching `NuclideData.nuclide_names` order.
        area_repository (float): Cross-sectional area represented by the
            1-D model, in m**2.
        porosity (float | None): Porosity of the source zone. If `None`,
            it is auto-detected from `repository_discharge.host_rock`.
    """

    inventory_mol: list[float]
    area_repository: float
    porosity: float | None = None


@dataclass
class RepositoryDischarge:
    """Store repository/ewg discharge post-processing configuration,
    used to compute the ewg-discharge quantities of interest.

    Attributes:
        host_rock (str | int | list[str | int]): One or more geological
            unit names and/or OGS medium IDs that make up the
            containment-providing rock zone (ewg), for example
            `["Claystone"]` or `[4, 5]`.
        fraction_type (str): "mass_fraction" or "atom_fraction": whether
            discharge fractions and rates are by mass or by atoms.
    """

    host_rock: str | int | list[str | int]
    fraction_type: str = "mass_fraction"

    def __post_init__(self):
        # Imported locally to avoid a circular import
        from yaml2nuctrans.post_processing.repository_discharge import (
            FRACTION_TYPES,
        )

        if self.fraction_type not in FRACTION_TYPES:
            raise ValueError(
                f"`repository_discharge.fraction_type` must be one of "
                f"{FRACTION_TYPES}, not '{self.fraction_type}'."
            )


@dataclass
class NuclideInitialCondition:
    """Store initial-condition definitions for all nuclides.

    Attributes:
        types (list[str]): Initial-condition type for every nuclide, each
            "Constant" or "Function".
        values (list[float | str]): Initial-condition value for every
            nuclide: a plain number for a "Constant" entry, or an OGS
            expression string for a "Function" entry.
        source_concentration (SourceConcentrationSpec | None): Per-nuclide
            inventories to derive `types`/`values` from, via
            `fem_source_concentration`. `None` if `types`/`values` were given directly instead.
    """

    types: list[str]
    values: list[float | str]
    source_concentration: SourceConcentrationSpec | None = None

    def fem_source_concentration(self, source, mesh):
        """Resolve `types`/`values` from `source_concentration`.

        Args:
            source (PointSource1D | LineSource1D): Source geometry.
            mesh (str | pathlib.Path | pyvista.DataSet): The domain mesh,
                used to read the node spacing around the source zone.
        """
        if self.source_concentration is None:
            return

        # Imported locally to avoid a circular import
        from yaml2nuctrans.ogs_parameters.source_concentration import (
            build_source_concentration_ic,
        )

        types = []
        values = []
        for inventory_mol in self.source_concentration.inventory_mol:
            resolved = build_source_concentration_ic(
                mesh=mesh,
                source=source,
                inventory_mol=inventory_mol,
                porosity=self.source_concentration.porosity,
                area_repository=self.source_concentration.area_repository,
            )
            types.append(resolved["type"])
            values.append(resolved["value"])

        self.types = types
        self.values = values


@dataclass
class NuclideBoundaryCondition:
    """Store boundary-condition definitions for all nuclides.

    Attributes:
        types (list[str]): Boundary-condition type for every nuclide.
        meshes (list[str]): Mesh name for every nuclide boundary
            condition.
        values (list[str]): Boundary-condition value, parameter, or
            Python-function name for every nuclide.
    """

    types: list[str]
    meshes: list[str]
    values: list[str]


@dataclass
class PressureSetup:
    """Store initial and boundary pressures.

    Attributes:
        pressure_initial (float): Initial pressure in Pa.
        pressure_top (float): Pressure at the top boundary in Pa.
        pressure_bottom (float): Pressure at the bottom boundary in Pa.
    """

    pressure_initial: float
    pressure_top: float
    pressure_bottom: float


@dataclass
class ProcessCoupling:
    """Store enabled transport and reaction mechanisms.

    Attributes:
        decay (bool): Whether radioactive decay is enabled.
        diffusion (bool): Whether diffusion is enabled.
        advection (bool): Whether advection is enabled.
        sorption (bool): Whether sorption is enabled.
    """

    decay: bool
    diffusion: bool
    advection: bool
    sorption: bool


def _same_lengths(where, **lists):
    """Raise unless the lists, which go together entry by entry, have the
    same length; a list left out of the YAML takes its default, which may
    not fit one the YAML gives."""
    lengths = {key: len(values) for key, values in lists.items()}
    if len(set(lengths.values())) > 1:
        raise ValueError(
            f"{where}: {', '.join(lengths)} go together entry by entry, so they need "
            f"the same length, got {lengths}. A key left out of the YAML takes its "
            "default, so give these together."
        )


def _given(data, **fields):
    """Keyword arguments for the fields whose YAML key `data` has, given as
    `field=(yaml_key, convert)`; the others keep their defaults."""
    return {name: convert(data[key]) for name, (key, convert) in fields.items() if key in data}


def _floats(values):
    return [float(value) for value in values]


def _ints(values):
    return [int(value) for value in values]


# The defaults below are the values every YAML in this repository uses; a
# key left out of the YAML's `sim_setup` block, or the whole block, takes them.


@dataclass
class ProcessSettings:
    """Store OGS process and nonlinear-solution settings.

    Attributes:
        nonlinear_solver_name (str): Name of the nonlinear solver.
        convergence_type (str): OGS nonlinear convergence criterion.
        norm_type (str): Norm used for convergence checks.
        relative_tolerances (list[float] | None): Relative tolerances, one per
            process variable; None for 1e-16 each.
        time_discretization (str): Time-discretization scheme.
    """

    nonlinear_solver_name: str = "basic_picard"
    convergence_type: str = "PerComponentDeltaX"
    norm_type: str = "NORM2"
    relative_tolerances: list[float] | None = None
    time_discretization: str = "BackwardEuler"


@dataclass
class FixedTimeStepping:
    """Store fixed time-stepping configuration.

    Attributes:
        time_stepping_type (str): OGS time-stepping type.
        t_initial (float): Initial simulation time in seconds.
        t_end (float): End simulation time in seconds; 1e6 yr by default.
        time_steps (list[float]): Time-step sizes in seconds; 1, 10, 100,
            1000 and 10000 yr by default.
        repeats (list[int]): Number of repeats for each time-step size.
    """

    time_stepping_type: str = "FixedTimeStepping"
    t_initial: float = 0.0
    t_end: float = 31557600000000.0
    time_steps: list[float] = field(
        default_factory=lambda: [31557600.0, 315576000.0, 3155760000.0, 31557600000.0, 315576000000.0]
    )
    repeats: list[int] = field(default_factory=lambda: [100, 90, 90, 90, 90])

    def __post_init__(self):
        _same_lengths(
            "sim_setup.timeloop.processes.time_stepping",
            time_step=self.time_steps,
            repeat=self.repeats,
        )


@dataclass
class IterationNumberBasedTimeStepping:
    """Store iteration-number-based time-stepping configuration.

    Attributes:
        time_stepping_type (str): OGS time-stepping type.
        t_initial (float): Initial simulation time in seconds.
        t_end (float): End simulation time in seconds.
        initial_dt (int): Initial time-step size in seconds.
        minimum_dt (int): Minimum time-step size in seconds.
        maximum_dt (int): Maximum time-step size in seconds.
        number_iterations (list[int]): Number of iterations for each time-step size.
        multiplier (list[float]): Multiplier for each time-step size.
    """

    time_stepping_type: str
    t_initial: float
    t_end: float
    initial_dt: int
    minimum_dt: int
    maximum_dt: int
    number_iterations: list[int]
    multiplier: list[float]


@dataclass
class OutputSettings:
    """Store OGS output scheduling configuration.

    Attributes:
        repeats (list[int]): Number of output schedule repetitions.
        each_steps (list[int]): Output interval in time steps.
    """

    repeats: list[int] = field(default_factory=lambda: [10, 9, 9, 9, 9])
    each_steps: list[int] = field(default_factory=lambda: [10, 10, 10, 10, 10])

    def __post_init__(self):
        _same_lengths(
            "sim_setup.timeloop.output", repeat=self.repeats, each_steps=self.each_steps
        )


@dataclass
class NonLinearSolver:
    """Store nonlinear solver configuration.

    Attributes:
        name (str): Solver name used by process settings.
        solver_type (str): Nonlinear solver type, for example "Picard".
        max_iter (int): Maximum number of nonlinear iterations.
        linear_solver (str): Name of the associated linear solver.
    """

    name: str = "basic_picard"
    solver_type: str = "Picard"
    max_iter: int = 10
    linear_solver: str = "general_linear_solver"


@dataclass
class LinearSolver:
    """Store the linear solvers, one list entry per backend.

    Attributes:
        name (list[str]): Linear solver names.
        kind (list[str]): Backends, for example "lis".
        prefix (list[str | None]): Backend-specific options prefixes.
        solver_type (list[str]): Algorithms, for example "cg" or "SparseLU".
        precon_type (list[str]): Preconditioner types.
        max_iteration_step (list[int]): Maximum linear iterations.
        error_tolerance (list[float]): Linear-solver tolerances.
    """

    name: list[str] = field(default_factory=lambda: ["general_linear_solver"] * 3)
    kind: list[str] = field(default_factory=lambda: ["lis", "eigen", "petsc"])
    prefix: list[str | None] = field(default_factory=lambda: [None, None, "hc"])
    solver_type: list[str] = field(default_factory=lambda: ["cg", "SparseLU", "bcgs"])
    precon_type: list[str] = field(default_factory=lambda: ["jacobi", "ILUT", "bjacobi"])
    max_iteration_step: list[int] = field(default_factory=lambda: [20000, 10000, 20000])
    error_tolerance: list[float] = field(default_factory=lambda: [1e-16, 1e-14, 1e-8])

    def __post_init__(self):
        _same_lengths("sim_setup.linear_solver", **vars(self))


@dataclass
class TimeLoop:
    """Store all time-loop, process, solver, and output settings.

    Attributes:
        processes (ProcessSettings): OGS process settings.
        time_stepping (FixedTimeStepping | IterationNumberBasedTimeStepping):
            Time-stepping setup.
        output (OutputSettings): Output scheduling settings.
    """

    processes: ProcessSettings = field(default_factory=ProcessSettings)
    time_stepping: FixedTimeStepping | IterationNumberBasedTimeStepping = field(
        default_factory=FixedTimeStepping
    )
    output: OutputSettings = field(default_factory=OutputSettings)


@dataclass
class ConvergenceSettings:
    """Store the discretization-check and solver-report options of the
    `convergence` YAML block. Reports go to the model's output directory.

    Attributes:
        check_discretization (bool): Before the model runs, refine the
            mesh and the time steps on the stiffest case and write the
            errors and the proposed discretization (the coarsest one
            within `relative_discretization_tolerance`) to
            `discretization_check.txt`.
        use_proposed_discretization (bool): Run the model with the
            proposed discretization; runs the check even if
            `check_discretization` is false.
        print_solver_convergence (bool): Write each run's nonlinear-solver
            summary to `solver_convergence.txt`.
        relative_discretization_tolerance (float): Largest acceptable
            estimated discretization error of each refinement study (mesh,
            time steps), as the relative L2 error of the concentration
            profile at the comparison time.
        mesh_refinement_factors (list[int]): Divisors of the mesh sizes,
            starting at 1 (the YAML's mesh); empty to skip the mesh study.
        time_refinement_factors (list[int]): Divisors of the time steps,
            starting at 1 (the YAML's steps); empty to skip the time study.
        comparison_time_years (float | None): Comparison time, in years;
            None for t_end.
    """

    check_discretization: bool = False
    use_proposed_discretization: bool = False
    print_solver_convergence: bool = False
    relative_discretization_tolerance: float = 0.01
    mesh_refinement_factors: list[int] = field(default_factory=lambda: [1, 2, 4, 8])
    time_refinement_factors: list[int] = field(default_factory=lambda: [1, 2, 4, 8])
    comparison_time_years: float | None = None

    def __post_init__(self):
        for name in (
            "check_discretization", "use_proposed_discretization", "print_solver_convergence"
        ):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(
                    f"convergence.{name} must be true or false, got {getattr(self, name)!r}."
                )
        # float(): PyYAML reads 1e-2 (no decimal point) as a string.
        tolerance = float(self.relative_discretization_tolerance)
        if not tolerance > 0:
            raise ValueError(
                f"convergence.relative_discretization_tolerance must be > 0, got {tolerance}."
            )
        self.relative_discretization_tolerance = tolerance
        if self.comparison_time_years is not None:
            self.comparison_time_years = float(self.comparison_time_years)
        for name in ("mesh_refinement_factors", "time_refinement_factors"):
            factors = list(getattr(self, name) or [])
            whole = all(float(factor).is_integer() for factor in factors)
            if factors and not (
                whole
                and len(factors) >= 2
                and factors[0] == 1
                and all(a < b for a, b in zip(factors, factors[1:]))
            ):
                raise ValueError(
                    f"convergence.{name} must be increasing whole numbers starting "
                    f"at 1, such as [1, 2, 4, 8], or empty to skip; got {factors}."
                )
            setattr(self, name, [int(factor) for factor in factors])
        if self.check_discretization or self.use_proposed_discretization:
            for name in ("mesh_refinement_factors", "time_refinement_factors"):
                message = _shared_ratio_warning(name, getattr(self, name))
                if message:
                    warnings.warn(message, RefinementFactorWarning)


class RefinementFactorWarning(UserWarning):
    """Refinement factors that do not share one ratio."""


def _shared_ratio_warning(name, factors):
    """Warning message if the refinement factors do not share one ratio.

    The observed order p comes from three runs refined by the same ratio:
    the error estimate takes it from the three finest, and the report checks
    that it has settled with the two finest triples.

    Returns:
        str | None: The message, or None if every factor is the previous
        one times the same ratio (two factors or none always are).
    """
    if all(b * b == a * c for a, b, c in zip(factors, factors[1:], factors[2:])):
        return None
    ratios = ", ".join(f"{b / a:.3g}" for a, b in zip(factors, factors[1:]))
    a, b, c = factors[-3:]
    if b * b == a * c:
        consequence = (
            f"p comes from the {a}-{b}-{c} runs only, and the report cannot check "
            "that it has settled, which needs the two finest triples."
        )
    else:
        consequence = (
            "the three finest runs give no p, so the estimated errors fall back to "
            "the difference to the finest run, which underestimates them."
        )
    return (
        f"convergence.{name} {factors} do not share one ratio (ratios {ratios}). "
        "The error estimate uses the observed order p of runs refined by the same "
        f"ratio: with these factors, {consequence} Use one ratio, such as "
        "[1, 2, 4, 8] or [1, 3, 9]."
    )


@dataclass
class SimSetUp:
    """Store all time-loop, process, solver, and output settings.

    Attributes:
        timeloop (TimeLoop): Time-loop configuration.
        non_linear_solver (NonLinearSolver): Nonlinear solver setup.
        linear_solvers (LinearSolver): Available linear solvers.
    """

    timeloop: TimeLoop = field(default_factory=TimeLoop)
    non_linear_solver: NonLinearSolver = field(default_factory=NonLinearSolver)
    linear_solvers: LinearSolver = field(default_factory=LinearSolver)


@dataclass
class SimulationConfig:
    """Store the complete OGS Python-boundary-condition configuration.

    Attributes:
        project_name (str): Use it for the OGS project name and output folder.
        create_python_bc (bool): Whether Python boundary conditions are
            enabled.
        python_bc_source_value (float): Constant concentration at the source location.
        create_meshes (bool): Whether meshes are created automatically.
        mesh_dimension (int): Mesh dimension, for example 1 for 1D.
        source (Source): Source geometry and location.
        process_variables (list[str]): Primary OGS process variables.
        secondary_variables (str): Secondary variables to output.
        initial_condition_nuclide (NuclideInitialCondition): Nuclide
            initial conditions.
        boundary_condition_nuclide (NuclideBoundaryCondition): Nuclide
            boundary conditions.
        pressure_setup (PressureSetup): Pressure initial and boundary
            conditions.
        process_options (ProcessCoupling): Enabled mechanisms.
        sim_setup (SimSetUp): Simulation setup configuration.
        repository_discharge (RepositoryDischarge | None): Zone and ewg
            discharge configuration, required only when
            `quantity_of_interests` includes an ewg-discharge QoI
            (`ALL_DISCHARGE_QOIS`).
        mesh_params (dict): Optional mesh-size overrides (`dz_min`,
            `dz_max`, `mz_min`, `mz_max`) read from the `create_meshes`
            YAML block.
        convergence (ConvergenceSettings): Discretization check and
            solver-report options; all off without a `convergence` block.
    """

    project_name: str
    create_python_bc: bool
    python_bc_source_value: float
    create_meshes: bool
    mesh_dimension: int
    meshes: Meshes
    quantity_of_interests: list
    source: PointSource1D | LineSource1D
    process_variables: list[str]
    secondary_variables: list[str]
    initial_condition_nuclide: NuclideInitialCondition
    boundary_condition_nuclide: NuclideBoundaryCondition
    pressure_setup: PressureSetup
    process_options: ProcessCoupling
    sim_setup: SimSetUp = field(default_factory=SimSetUp)
    repository_discharge: RepositoryDischarge | None = None
    mesh_params: dict = field(default_factory=dict)
    convergence: ConvergenceSettings = field(default_factory=ConvergenceSettings)

    @classmethod
    def from_yaml(cls, filename):
        """Create simulation configuration from a YAML file.

        A `sim_setup` block left out, or any key left out of it, takes the
        default of its dataclass field (`ProcessSettings`, `FixedTimeStepping`,
        `OutputSettings`, `NonLinearSolver`, `LinearSolver`).

        Args:
            filename (str or pathlib.Path): Configuration YAML path.

        Returns:
            SimulationConfig: Parsed simulation configuration.

        Raises:
            FileNotFoundError: If the YAML file does not exist.
            KeyError: If a required YAML key is missing.
        """
        filename = Path(filename)

        if not filename.is_file():
            raise FileNotFoundError(
                f"Configuration YAML file was not found: {filename}"
            )

        with filename.open(encoding="utf-8") as file:
            data = yaml.safe_load(file)

        create_meshes_data = data["create_meshes"]
        if isinstance(create_meshes_data, dict):
            create_meshes_enabled = bool(create_meshes_data.get("enabled", True))
            mesh_params_from_data = {
                key: float(create_meshes_data[key])
                for key in ("dz_min", "dz_max", "mz_min", "mz_max")
                if create_meshes_data.get(key) is not None
            }
        else:
            create_meshes_enabled = bool(create_meshes_data)
            mesh_params_from_data = {}

        source_data = data["source"]
        mesh_dimension_from_data = int(data["mesh_dimension"])

        if source_data["type"] == "point" and mesh_dimension_from_data == 1:
            source_from_data = PointSource1D(
                source_type="point", loc=float(source_data["loc"])
            )
        if source_data["type"] == "line" and mesh_dimension_from_data == 1:
            source_from_data = LineSource1D(
                source_type="line",
                start_loc=float(source_data["start_loc"]),
                end_loc=float(source_data["end_loc"]),
            )

        if ("mesh_names" not in data) and mesh_dimension_from_data == 1:
            meshes_from_data = Meshes(
                dimension=3,
                domain="domain",
                top="point_top",
                bottom="point_bottom",
                reactive_domain="reactive_domain",
            )
        if ("mesh_names" in data) and mesh_dimension_from_data == 1:
            mesh_data = data["mesh_names"]
            meshes_from_data = Meshes(
                dimension=3,
                domain=mesh_data["domain"],
                top=mesh_data["top"],
                bottom=mesh_data["bottom"],
                reactive_domain=mesh_data["reactive_domain"],
            )

        initial_data = data["initial_condition_nuclide"]

        if "source_concentration" in initial_data:
            source_concentration_data = initial_data["source_concentration"]
            porosity_data = source_concentration_data.get("porosity")
            source_concentration_spec = SourceConcentrationSpec(
                inventory_mol=[
                    float(value) for value in source_concentration_data["inventory_mol"]
                ],
                area_repository=float(source_concentration_data["area_repository"]),
                porosity=(
                    float(porosity_data) if porosity_data is not None else None
                ),
            )
            initial_types = []
            initial_values = []
        else:
            source_concentration_spec = None
            initial_types = list(initial_data["type"])
            initial_values = []
            for condition_type, value in zip(
                initial_data["type"], initial_data["value"], strict=True
            ):
                if condition_type == "Constant":
                    initial_values.append(float(value))
                elif condition_type == "Function":
                    initial_values.append(str(value))
                else:
                    raise NotImplementedError(
                        f"Initial-condition type '{condition_type}' is not "
                        "supported for initial_condition_nuclide; expected "
                        "'Constant' or 'Function'."
                    )

        repository_discharge_data = data.get("repository_discharge")
        repository_discharge = None
        if repository_discharge_data is not None:
            repository_discharge = RepositoryDischarge(
                host_rock=repository_discharge_data["host_rock"],
                fraction_type=repository_discharge_data.get(
                    "fraction_type", "mass_fraction"
                ),
            )

        boundary_data = data["boundary_condition_nuclide"]
        pressure_data = data["pressure_setup"]
        sim_setup_data = data.get("sim_setup") or {}
        timeloop_data = sim_setup_data.get("timeloop") or {}
        process_data = timeloop_data.get("processes") or {}
        stepping_data = process_data.get("time_stepping") or {}
        stepping_type = stepping_data.get("type", "FixedTimeStepping")
        stepping_common = {
            "time_stepping_type": ("type", str),
            "t_initial": ("t_initial", float),
            "t_end": ("t_end", float),
        }
        if stepping_type == "FixedTimeStepping":
            time_stepping = FixedTimeStepping(
                **_given(
                    stepping_data,
                    **stepping_common,
                    time_steps=("time_step", _floats),
                    repeats=("repeat", _ints),
                )
            )
        elif stepping_type == "IterationNumberBasedTimeStepping":
            time_stepping = IterationNumberBasedTimeStepping(
                **_given(
                    stepping_data,
                    **stepping_common,
                    initial_dt=("initial_dt", int),
                    minimum_dt=("minimum_dt", int),
                    maximum_dt=("maximum_dt", int),
                    number_iterations=("number_iterations", _ints),
                    multiplier=("multiplier", _floats),
                )
            )
        else:
            raise NotImplementedError(
                f"Time-stepping type '{stepping_type}' is not supported; expected "
                "'FixedTimeStepping' or 'IterationNumberBasedTimeStepping'."
            )
        sim_setup = SimSetUp(
            timeloop=TimeLoop(
                processes=ProcessSettings(
                    **_given(
                        process_data,
                        nonlinear_solver_name=("nonlinear_solver_name", str),
                        convergence_type=("convergence_type", str),
                        norm_type=("norm_type", str),
                        relative_tolerances=("relative_tol", _floats),
                        time_discretization=("time_discretization", str),
                    )
                ),
                time_stepping=time_stepping,
                output=OutputSettings(
                    **_given(
                        timeloop_data.get("output") or {},
                        repeats=("repeat", _ints),
                        each_steps=("each_steps", _ints),
                    )
                ),
            ),
            non_linear_solver=NonLinearSolver(
                **_given(
                    sim_setup_data.get("non_linear_solver") or {},
                    name=("name", str),
                    solver_type=("type", str),
                    max_iter=("max_iter", int),
                    linear_solver=("linear_solver", str),
                )
            ),
            linear_solvers=LinearSolver(
                **_given(
                    sim_setup_data.get("linear_solver") or {},
                    name=("name", list),
                    kind=("kind", list),
                    prefix=("prefix", list),
                    solver_type=("solver_type", list),
                    precon_type=("precon_type", list),
                    max_iteration_step=("max_iteration_step", _ints),
                    error_tolerance=("error_tolerance", _floats),
                )
            ),
        )

        return cls(
            project_name=str(data["project_name"]),
            create_python_bc=bool(data["create_python_bc"]),
            python_bc_source_value=float(data["python_bc_source_value"]),
            create_meshes=create_meshes_enabled,
            mesh_params=mesh_params_from_data,
            mesh_dimension=mesh_dimension_from_data,
            meshes=meshes_from_data,
            quantity_of_interests=data["quantity_of_interests"],
            source=source_from_data,
            process_variables=list(data["process_variables"]),
            secondary_variables=data["secondary_variables"],
            initial_condition_nuclide=NuclideInitialCondition(
                types=initial_types,
                values=initial_values,
                source_concentration=source_concentration_spec,
            ),
            boundary_condition_nuclide=NuclideBoundaryCondition(
                types=list(boundary_data["type"]),
                meshes=list(boundary_data["mesh"]),
                values=list(boundary_data["value"]),
            ),
            pressure_setup=PressureSetup(
                pressure_initial=float(pressure_data["pressure_initial"]),
                pressure_top=float(pressure_data["pressure_top"]),
                pressure_bottom=float(pressure_data["pressure_bottom"]),
            ),
            process_options=ProcessCoupling(
                decay=bool(data["decay"]),
                diffusion=bool(data["diffusion"]),
                advection=bool(data["advection"]),
                sorption=bool(data["sorption"]),
            ),
            sim_setup=sim_setup,
            repository_discharge=repository_discharge,
            convergence=ConvergenceSettings(**(data.get("convergence") or {})),
        )

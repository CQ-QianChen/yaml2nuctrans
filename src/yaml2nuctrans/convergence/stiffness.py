import copy
import math
import re

import radioactivedecay as rd

from yaml2nuctrans.meshing.mesh_1d import CreateMesh1D
from yaml2nuctrans.ogs_parameters.medium_properties import MediumProperties
from yaml2nuctrans.ogs_parameters.nuclide_properties import NuclidePropertiesCollection
from yaml2nuctrans.ogs_parameters.phase_properties import PhaseProperties
from yaml2nuctrans.primary_parameters.geometry import Units1D
from yaml2nuctrans.sampling.apply_sampled_data import apply_sample

GRAVITY = 9.80665  # m/s^2, as in generate_ogsprj
# The plume reaches diffusive distance xi = sum(L / sqrt(D_a)) <= 6 sqrt(t),
# with t = t_end - t_initial;
# beyond that, concentrations are below erfc(3) ~ 2e-5 of the source.
REACH_FACTOR = 6.0


def compute_stiffness(geometry_database, rock_database, nuclide_database, sim_config):
    """Stiffness of the databases' current values: a dict with "min_length"
    (m, smaller is stiffer), "limiting" (what sets it), "max_velocity" (m/s),
    "darcy_flux" (m/s, positive upward), "lengths" ((length, label) pairs,
    ascending) and "reached_layers" (per reached layer and nuclide: "nuclide",
    "rock", "bottom", "top", "apparent_diffusivity", "velocity",
    "peclet_length")."""
    scheme = sim_config.sim_setup.timeloop.processes.time_discretization
    if scheme != "BackwardEuler":
        raise ValueError(
            f"time_discretization '{scheme}' is not supported: these length "
            "scales assume implicit, damping BackwardEuler, where accuracy "
            "limits the step; explicit or Crank-Nicolson schemes are limited "
            "by stability, which is worst for the largest diffusivity instead."
        )
    options = sim_config.process_options
    if not (options.diffusion or options.advection):
        raise ValueError(
            "Without diffusion and advection there is no transport to refine: "
            "concentrations only decay in place, so the mesh does not matter."
        )
    stepping = sim_config.sim_setup.timeloop.time_stepping
    dt = first_time_step(sim_config)
    duration = float(stepping.t_end) - float(stepping.t_initial)

    # Same layering as CreateMesh1D: each interval between sorted interfaces
    # belongs to the rock named by its lower interface.
    interfaces = sorted(
        Units1D.from_geometry_data(geometry_database).interfaces.items(),
        key=lambda item: item[1],
    )
    layer_bounds = [
        (re.sub(r"_bottom$", "", name), bottom, top)
        for (name, bottom), (_, top) in zip(interfaces, interfaces[1:])
    ]
    media = MediumProperties.from_rock_data(rock_data=rock_database)
    nuclide_properties = NuclidePropertiesCollection.from_databases(
        rock_data=rock_database, nuclide_data=nuclide_database
    )
    flux = 0.0
    if options.advection:
        flux = _darcy_flux(
            layer_bounds, media, rock_database, sim_config.pressure_setup
        )
    if not options.diffusion and flux == 0.0:
        raise ValueError(
            "Advection is the only transport, but the Darcy flux is zero "
            "(pressure_bottom - pressure_top equals the hydrostatic pressure "
            "difference), so there is no transport to refine."
        )
    source = sorted(CreateMesh1D.get_source_location(sim_config.source))

    lengths = []
    reached_layers = []
    max_velocity = 0.0
    for nuclide in nuclide_database.nuclide_names:
        decay_rate = (
            math.log(2) / rd.Nuclide(nuclide).half_life() if options.decay else 0.0
        )
        column = []
        for rock, bottom, top in layer_bounds:
            properties = nuclide_properties.get(rock, "AqueousLiquid", nuclide)
            # Mirror generate_ogsprj's switches for disabled processes.
            pore_diffusion = (
                properties.pore_diffusion.value if options.diffusion else 0.0
            )
            retardation = (
                properties.retardation_factor.value if options.sorption else 1.0
            )
            porosity = media.get(rock).porosity.value
            column.append(
                {
                    "rock": rock,
                    "bottom": bottom,
                    "top": top,
                    "apparent_diffusivity": pore_diffusion / retardation,
                    "velocity": abs(flux) / (porosity * retardation),
                    "peclet_length": (
                        porosity * pore_diffusion / abs(flux) if flux else math.inf
                    ),
                }
            )

        for layer in _reached_layers(column, source, duration, flux):
            reached_layers.append({"nuclide": nuclide, **layer})
            diffusivity = layer["apparent_diffusivity"]
            where = f"in {layer['rock']} ({nuclide})"
            # Only the lengths of processes that are on.
            if options.diffusion:
                lengths.append(
                    (math.sqrt(diffusivity * dt), f"diffusion_length {where}")
                )
                if decay_rate:
                    lengths.append(
                        (math.sqrt(diffusivity / decay_rate), f"decay_length {where}")
                    )
                if flux:
                    lengths.append((layer["peclet_length"], f"peclet_length {where}"))
            elif flux and decay_rate:
                # Without diffusion, concentration decays as exp(-lambda x / v)
                lengths.append(
                    (layer["velocity"] / decay_rate, f"advection_decay_length {where}")
                )
            lengths.append((layer["top"] - layer["bottom"], f"thickness {where}"))
            max_velocity = max(max_velocity, layer["velocity"])

    lengths.sort(key=lambda item: item[0])
    return {
        "min_length": lengths[0][0],
        "limiting": lengths[0][1],
        "max_velocity": max_velocity,
        "darcy_flux": flux,
        "lengths": lengths,
        "reached_layers": reached_layers,
    }


def first_time_step(sim_config):
    """First time step, s: the narrowest fronts form in it."""
    stepping = sim_config.sim_setup.timeloop.time_stepping
    if stepping.time_stepping_type == "FixedTimeStepping":
        return float(stepping.time_steps[0])
    return float(stepping.initial_dt)


def find_stiffest_case(
    uncertain_parameters, geometry_database, rock_database, nuclide_database, sim_config
):
    """Stiffest combination of the uncertain parameters' database bounds
    (only the names of `uncertain_parameters` are used): (the case as a
    one-sample `uncertain_parameters` dict for `apply_sample(0, ...)`, its
    `compute_stiffness` result)."""
    options = sim_config.process_options
    bounds = _read_bounds(
        uncertain_parameters, geometry_database, rock_database, nuclide_database
    )
    databases = copy.deepcopy((geometry_database, rock_database, nuclide_database))

    def rank(values):
        apply_sample(0, _as_sample(values), *databases)
        result = compute_stiffness(*databases, sim_config)
        all_lengths = [length for length, _ in result["lengths"]]
        if options.diffusion:
            return (result["min_length"], -result["max_velocity"], all_lengths)
        return (-result["max_velocity"], result["min_length"], all_lengths)

    values = {key: nominal for key, (nominal, _, _) in bounds.items()}
    best = rank(values)
    improved = True
    while improved:
        improved = False
        for key, (_, lower, upper) in bounds.items():
            for bound in (lower, upper):
                if bound == values[key]:
                    continue
                trial = {**values, key: bound}
                trial_rank = rank(trial)
                if trial_rank < best:
                    values, best, improved = trial, trial_rank, True

    # A bound chosen early can stop mattering later (e.g. for a layer the
    # plume no longer reaches); return such parameters to nominal.
    for key, (nominal, _, _) in bounds.items():
        trial = {**values, key: nominal}
        if rank(trial) == best:
            values = trial

    apply_sample(0, _as_sample(values), *databases)
    return _as_sample(values), compute_stiffness(*databases, sim_config)


def _read_bounds(
    uncertain_parameters, geometry_database, rock_database, nuclide_database
):
    """Return {(category, owner, name): (nominal, lower, upper)} from the databases."""
    bounds = {}
    for category, owners in uncertain_parameters.items():
        for owner, names in owners.items():
            for name in names:
                if category == "geometry":
                    entry = geometry_database.by_rock_interface[name]
                elif category == "rock_data":
                    entry = rock_database.get(owner).get_property(name)
                elif category == "nuclide_water_diffusivity_data":
                    entry = nuclide_database.get(name).get_nuclide_water_diffusivity(
                        owner
                    )
                elif category == "nuclide_sorption_data":
                    entry = nuclide_database.get(name).get_sorption_coefficient(owner)
                else:
                    raise ValueError(
                        f"Unknown uncertain-parameter category '{category}'."
                    )

                label = f"{category}/{owner}/{name}"
                raw = (entry.value, entry.value_min, entry.value_max)
                try:
                    nominal, lower, upper = (float(value) for value in raw)
                except (TypeError, ValueError):
                    nominal = lower = upper = math.nan
                if not all(math.isfinite(value) for value in (nominal, lower, upper)):
                    raise ValueError(
                        f"{label}: value, value_min and value_max must be finite "
                        f"numbers, got {raw[0]!r}, {raw[1]!r}, {raw[2]!r}."
                    )
                if lower > upper:
                    raise ValueError(
                        f"{label}: value_min ({lower}) is larger than value_max ({upper})."
                    )
                bounds[(category, owner, name)] = (nominal, lower, upper)
    return bounds


def _as_sample(values):
    sample = {}
    for (category, owner, name), value in values.items():
        sample.setdefault(category, {}).setdefault(owner, {})[name] = [value]
    return sample


def _darcy_flux(layer_bounds, media, rock_database, pressure_setup):
    """Steady Darcy flux through the layers in series, m/s, positive upward."""
    phases = PhaseProperties.from_rock_data(rock_data=rock_database)
    resistance = hydrostatic = 0.0
    for rock, bottom, top in layer_bounds:
        liquid = phases.get(rock, "AqueousLiquid")
        resistance += (
            liquid.viscosity.value * (top - bottom) / media.get(rock).permeability.value
        )
        hydrostatic += liquid.density.value * GRAVITY * (top - bottom)
    driving = pressure_setup.pressure_bottom - pressure_setup.pressure_top
    # Hydrostatic pressures give no flow; isclose absorbs round-off in the sum.
    if math.isclose(driving, hydrostatic):
        return 0.0
    return (driving - hydrostatic) / resistance


def _reached_layers(column, source, duration, flux):
    """Layers of one nuclide's column the plume reaches within `duration` s:
    those the source zone touches, those within diffusive distance
    xi <= REACH_FACTOR sqrt(duration), and downstream those within
    `duration` of advective travel."""
    source_low, source_high = source
    # The initial concentration is set on the source zone's nodes, so it
    # extends half an element into the neighbours: a layer inside the zone,
    # and both layers at an interface the zone ends on, hold source mass.
    reached = [
        layer
        for layer in column
        if layer["bottom"] <= source_high and layer["top"] >= source_low
    ]
    upward = [
        (layer, layer["top"] - max(layer["bottom"], source_high))
        for layer in column
        if layer["top"] > source_high
    ]
    downward = [
        (layer, min(layer["top"], source_low) - layer["bottom"])
        for layer in reversed(column)
        if layer["bottom"] < source_low
    ]

    def travel(distance, speed):
        if distance == 0:
            return 0.0
        return distance / speed if speed > 0 else math.inf

    for walk, downstream in ((upward, flux > 0), (downward, flux < 0)):
        xi = travel_time = 0.0
        for layer, distance in walk:
            if xi > REACH_FACTOR * math.sqrt(duration) and not (
                downstream and travel_time <= duration
            ):
                break
            if layer not in reached:
                reached.append(layer)
            xi += travel(distance, math.sqrt(layer["apparent_diffusivity"]))
            travel_time += travel(distance, layer["velocity"])
    return reached

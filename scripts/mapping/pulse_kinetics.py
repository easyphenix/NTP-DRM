"""Compare pulsed and continuous chemistry at the same 35 W and electrical state."""

import argparse
from contextlib import redirect_stdout
from io import StringIO
import json
import os
from hashlib import sha256
from multiprocessing import Pool
from pathlib import Path
import sys
from types import SimpleNamespace

import cantera as ct
import numpy as np
import pandas as pd
from scipy import constants, integrate, sparse
from bolos import grid, parser, solver

from fixed_power_screening_core import ROOT as V2

CALC = V2 / "data/raw_1022/calc"
CROSS_SECTIONS = Path(os.environ.get("NTP_DRM_COLLISION_FILE", str(CALC / "CROSS_SECTION_DRM.dat")))
sys.path.insert(0, str(CALC))
from batch_calculation import SPECIES_WHITE_LIST, get_self_consistent_amps
from reaction_mapping import (DIRECT_MAPPING, POOL_MAPPING, append_electron_arrhenius_rates,
                              map_reaction_names, transform_equation_remove_electrons)
from simulation_state import SimulationState

TEMPERATURE = 300.
PRESSURE = ct.one_atm
GAS_DENSITY = PRESSURE / (constants.k * TEMPERATURE)
P_TARGET = 35.
HALF_PERIOD = .5 / 8500.
FEED = {"CH4": .5, "CO2": .5}
CORE = set(DIRECT_MAPPING) | {name for names in POOL_MAPPING.values() for name in names}
NAME = "Fig4_fixed35_afterglow_review"


class QuietTailSolver(solver.BoltzmannSolver):
    def _g(self, f):
        # Prevent roundoff in vanishing EEDF tails from corrupting quadrature.
        return np.clip(super()._g(np.maximum(f, 1e-30)), -60., 20.)


def transport(magnitudes, bins):
    """Use one EEDF for rates and field work on the same energy grid."""
    if not hasattr(integrate, "simps"):
        integrate.simps = integrate.simpson
    if not CROSS_SECTIONS.is_file():
        raise FileNotFoundError("Supply the Morgan collision export documented in README.md.")
    digest = sha256(CROSS_SECTIONS.read_bytes()).hexdigest()
    if digest != "f262731343d76e3a5f26ef9d845685c7951a2e11d7dba572033d801bcbf8bbda":
        raise ValueError("The collision export does not match the archived input checksum.")
    with CROSS_SECTIONS.open() as stream:
        collisions = [r for r in parser.parse(stream) if r["target"] in FEED]
    swarm = QuietTailSolver(grid.QuadraticGrid(0., 80., bins))
    swarm.load_collisions(collisions)
    for species, fraction in FEED.items():
        swarm.target[species].density = fraction
    swarm.kT = TEMPERATURE * constants.k / constants.e
    events = [p for _, p in swarm.iter_inelastic()]
    names = [f"{p.target} -> {p.product}" for p in events]
    chemistry = np.array([name in CORE for name in names])
    thresholds = np.array([p.threshold * p.target.density for p in events])
    data = []
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        last = None
        for td in magnitudes:
            swarm.EN = td * 1e-21
            swarm.init()
            seed = swarm.maxwell(.12 if td < 5. else 1.) if last is None else last
            distribution = swarm.converge(seed, maxn=1000, rtol=1e-8)
            last = np.maximum(distribution, 0.)
            growth = swarm._PQ(last, reactions=list(swarm.iter_growth())).dot(last).sum()
            momentum = swarm.sigma_m[1:-1] + growth / (solver.GAMMA * np.sqrt(swarm.benergy[1:-1]))
            field_work = np.dot(-swarm.DA[1:-1] / momentum, np.diff(last))
            # Exact fitted flux including the neutral thermal bath.
            delta_energy = np.diff(swarm.cenergy)
            diffusion = swarm.DA[1:-1] / momentum + swarm.DB[1:-1]
            drift = swarm.W[1:-1]
            z = drift * delta_energy / diffusion
            total_flux = -drift * (last[:-1] / np.expm1(-z) + last[1:] / np.expm1(z))
            thermal_to_electrons = np.dot(total_flux, delta_energy) - field_work
            operator = swarm._PQ(last).dot(last)
            discrete_loss = -np.dot(swarm.cenergy, operator) + growth * swarm.mean_energy(last)
            rates = np.array([swarm.rate(last, p) for p in events])
            if not np.isfinite(rates).all() or (rates < 0.).any() or field_work <= 0.:
                raise ValueError(f"Unusable Boltzmann solution at {td:g} Td")
            pn = constants.e * GAS_DENSITY
            data.append([pn * field_work, pn * discrete_loss, pn * thermal_to_electrons,
                         pn * (thresholds @ rates), pn * (thresholds[chemistry] @ rates[chemistry]),
                         (2./3.) * swarm.mean_energy(last), *rates[chemistry]])
    return [name for name, use in zip(names, chemistry) if use], np.array(data)


def power_and_rates(row, td_grid, swarm, names, *, target_power_w=P_TARGET):
    gap, width = row.gap_mm * 1e-3, row.width_mm * 1e-3
    amp_left, amp_right = get_self_consistent_amps(row.effective_voltage_kv, row.gap_mm, row.width_mm, .5)
    dx = gap / 512
    x = dx * (np.arange(512) + .5)
    volume = (2*np.pi*.1*dx) * (.004+x)
    field = (amp_left*np.exp(-.5*((x-width)/width)**2)
             + amp_right*np.exp(-.5*((x-gap-width)/width)**2))
    td = field / GAS_DENSITY / 1e-21
    if td.max() > td_grid[-1]:
        raise ValueError("Field exceeds electronic lookup")
    cells = np.column_stack([np.interp(td, td_grid, col, left=0.) for col in swarm.T])
    work, net_collisions, thermal, threshold, chemical, te = cells[:, :6].T
    # The field-width descriptor does not resolve Poisson charge or plasma volume.
    # Use one nonnegative effective electron weight, normalised by field work.
    ne = target_power_w / (work @ volume)
    average = ne * (volume @ cells[:, 6:]) / volume.sum()
    state = SimulationState()
    state.plasma_data = {
        "global_reaction_rates": list(zip(names, average)),
        "spatial_distribution": [
            dict(n_e=ne, T_e=t, volume_element=v) for t, v in zip(te, volume)
        ],
    }
    with redirect_stdout(StringIO()):
        map_reaction_names(state)
        append_electron_arrhenius_rates(state)
    rates = {name: rate for name, rate in state.plasma_data["global_reaction_rates"] if rate > 0.}
    ledger = dict(
        peak_reduced_field_td=float(td.max()),
        electron_work_w=float(ne*(work@volume)),
        net_electron_losses_w=float(ne*((net_collisions-thermal)@volume)),
        inelastic_threshold_w=float(ne*(threshold@volume)),
        mapped_chemical_w=float(ne*(chemical@volume)),
        effective_electron_weight_m3=float(ne),
    )
    ledger["phase_energy_balance_w"] = ledger["electron_work_w"] - ledger["net_electron_losses_w"]
    if abs(ledger["phase_energy_balance_w"]) > .01*target_power_w or ledger["mapped_chemical_w"] > target_power_w:
        raise ValueError(f"Electron energy balance error at ε={row.epsilon:g}, d={row.gap_mm:g}: {ledger}")
    return rates, ledger


def chemistry_phase(rates):
    phase = ct.Solution(str(CALC / "MECH_DRM_TEMP.yaml"))
    electron = phase.species("E")
    counter = ct.Species("E^+", {"E": -1.})
    counter.thermo = electron.thermo
    phase.add_species(counter)
    first = phase.n_reactions
    for equation, rate in rates.items():
        phase.add_reaction(ct.Reaction.from_dict(
            {"equation": transform_equation_remove_electrons(equation),
             "rate-constant": {"A": rate, "b": 0., "Ea": 0.}}, phase,
        ))
    phase.TPX = TEMPERATURE, PRESSURE, FEED
    return phase, range(first, phase.n_reactions)


def kinetics(gas, electron_indices, residence, duty, phases, exact_cycles=None, *, return_outlet=False):
    """Integrate the periodic-phase transport equation to the residence time.

    Upwind in phase, implicit in elapsed time, with a conserved flux between phase bins.
    The explicit option integrates the separate on/off intervals as a short-time check.
    """
    gas.TPX = TEMPERATURE, PRESSURE, FEED
    initial = gas.Y
    width = len(initial)
    mw = gas.molecular_weights
    inv_mw = 1./mw
    molar_density = PRESSURE / (ct.gas_constant * TEMPERATURE)
    def set_phase(y, gate):
        gas.set_unnormalized_mass_fractions(y)
        for index in electron_indices:
            gas.set_multiplier(gate, index)

    def production(y, gate):
        set_phase(y, gate)
        return gas.net_production_rates * mw / gas.density

    def derivative(y, gate):
        set_phase(y, gate)
        dx = gas.net_production_rates_ddCi
        reaction = gas.net_production_rates
        return mw[:, None] * (dx * inv_mw + np.outer(reaction/molar_density - dx@gas.X, inv_mw))

    def advance(y, duration, fun, jac):
        solution = integrate.solve_ivp(fun, (0., duration), y, method="BDF",
                                       jac=jac, rtol=3e-8, atol=2e-15)
        if not solution.success:
            raise ValueError(solution.message)
        return solution.y[:, -1]

    if exact_cycles is not None:
        def make_step(y, duration, gate):
            return advance(y, duration, lambda _, u: production(u, gate), lambda _, u: derivative(u, gate))
        y = initial
        averages = []
        for _ in range(exact_cycles):
            x = make_step(y, HALF_PERIOD*duty/2, 1./duty)
            y = make_step(x, HALF_PERIOD*duty/2, 1./duty)
            z = make_step(y, HALF_PERIOD*(1.-duty)/2, 0.)
            y = make_step(z, HALF_PERIOD*(1.-duty)/2, 0.)
            averages.append(duty*x + (1.-duty)*z)
        values = np.asarray(averages[-1:]) if exact_cycles else y[None, :]
    elif phases == 1:
        values = advance(initial, residence, lambda _, y: production(y, 1.),
                         lambda _, y: derivative(y, 1.))[None, :]
    else:
        if phases % 2:
            raise ValueError("Use an even number of phase bins")
        weights = np.repeat([duty, 1.-duty], phases//2)/(phases//2)
        gate = np.repeat([1./duty, 0.], phases//2)
        exchange = (np.roll(np.eye(phases), -1, axis=1) - np.eye(phases)) / (weights[:, None]*HALF_PERIOD)
        # Each phase receives its upstream neighbour from the periodic sequence.
        advective = sparse.kron(sparse.csr_matrix(exchange), sparse.eye(width), format="csc")
        np.testing.assert_allclose(weights @ exchange, 0., atol=1e-9)
        np.testing.assert_allclose(weights @ gate, 1., atol=1e-12)

        def rhs(_, flat):
            offset = flat.reshape(phases, width)
            drift = [production(y, a) for y, a in zip(initial+offset, gate)]
            transport = (np.roll(offset, 1, axis=0)-offset) / (weights[:, None]*HALF_PERIOD)
            return transport.ravel() + np.concatenate(drift)

        def jac(_, flat):
            blocks = [sparse.csc_matrix(derivative(y, a))
                      for y, a in zip(initial+flat.reshape(phases, width), gate)]
            return advective + sparse.block_diag(blocks, format="csc")

        end = advance(np.zeros(phases*width), residence, rhs, jac).reshape(phases, width)
        values = (initial+weights @ end)[None, :]

    element = np.array([[gas.n_atoms(i, symbol) for i in range(width)] for symbol in ("C", "H", "O")]) * inv_mw
    np.testing.assert_allclose(values@element.T, (initial@element.T)[None, :], rtol=2e-6, atol=1e-11)
    if np.min(values) < -1e-9:
        raise ValueError("Negative outlet mass fraction")
    # Use the same normalized mole-fraction conversion as the training library.
    stable = [gas.species_index(name) for name in SPECIES_WHITE_LIST]
    ch4 = gas.species_index("CH4")
    amount = values[-1] * inv_mw
    total = amount[stable].sum()
    if return_outlet:
        ch4, co2, h2, co = (amount[gas.species_index(name)]/total for name in ("CH4", "CO2", "H2", "CO"))
        return np.array([1.-2.*ch4, 1.-2.*co2, h2, co])
    conversion = 1.-2.*amount[ch4]/total
    return conversion



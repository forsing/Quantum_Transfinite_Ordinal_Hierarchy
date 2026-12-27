# Quantum_Transfinite_Ordinal_Hierarchy 



# =============================================================================
# Quantum_Transfinite_Ordinal_Hierarchy_V1.py
# =============================================================================
#
# Quantum Transfinite Ordinal Hierarchy V1
#
# Cantor Normal Form
# Noncommutative Ordinal Addition
# Ordinal Absorption
# Quantum Evolution
# Dual Quantum Density Memory
# Seven-Term Ordinal Distribution
# Exact Ordinal Normalization
# Exact Constrained Global MAP
#
# Python 3.11
# Qiskit 1.4.4
# Apple Silicon M1 Pro | 16 GB RAM
#
# =============================================================================


import math
import random
import re
import heapq

from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np

from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator, Statevector


random.seed(39)
np.random.seed(39)


# =============================================================================
# CSV
# =============================================================================



FILES = (
    Path("/Users/4c/Desktop/GHQ/data/loto7_4744_k103.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4744_k103_loto_2994.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4744_k103_loto_plus_1750.csv"),
)



# =============================================================================
# CONFIGURATION
# =============================================================================

N_NUMBERS = 39
DRAW_SIZE = 7

N_LEVELS = 4

TOTAL_QUBITS = 2
HILBERT_DIM = 2 ** TOTAL_QUBITS

MAX_CONSECUTIVE = 4

TRAIN_FRACTION = 0.70
VALIDATION_FRACTION = 0.15

MIN_HISTORY = 150

BATCH_SIZE = 256

DETAILS = False

EPS = 1.0e-14

# Granice ordinalnih nivoa zatvorenih intervala.
#
# 1-2    -> omega^0
# 3-5    -> omega^1
# 6-11   -> omega^2
# 12+    -> omega^3

LEVEL_BOUNDARIES = np.array(
    [3, 6, 12],
    dtype=np.int64,
)

QUANTUM_STRENGTHS = (
    0.50,
    1.00,
    1.50,
)

AGE_STRENGTHS = (
    0.50,
    1.00,
)

MEMORY_POWERS = (
    0.125,
    0.25,
    0.50,
    1.00,
    2.00,
    4.00,
)

ABSORPTION_POWERS = (
    0.25,
    0.50,
    1.00,
    1.50,
)


# =============================================================================
# DATA STRUCTURES
# =============================================================================

@dataclass(frozen=True)
class Parameters:

    quantum_strength: float
    age_strength: float
    memory_power: float
    absorption_power: float


@dataclass
class OrdinalHistory:

    coefficients: np.ndarray
    ages: np.ndarray
    levels: np.ndarray
    last_seen: np.ndarray
    order: np.ndarray


@dataclass
class QuantumMemory:

    retained: np.ndarray
    absorbed: np.ndarray
    retained_reference: np.ndarray
    absorbed_reference: np.ndarray
    transitions: int


@dataclass
class Evaluation:

    retained_scores: np.ndarray
    absorbed_scores: np.ndarray
    levels: np.ndarray
    order: np.ndarray
    targets: np.ndarray


@dataclass
class Result:

    filename: str
    validation_nll: float
    test_nll: float
    next_numbers: tuple
    parameters: Parameters
    retained_weights: np.ndarray
    absorbed_weights: np.ndarray
    levels: np.ndarray
    order: np.ndarray
    memory_signature: np.ndarray
    history: np.ndarray
    next_log_probability: float
    unconstrained_next: tuple


# =============================================================================
# NUMERICAL SAFETY
# =============================================================================

def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def check_finite(array, name):

    require(
        np.all(np.isfinite(array)),
        f"{name}: neispravne numericke vrednosti.",
    )


def check_unitary(matrix, name):

    identity = np.eye(
        matrix.shape[0],
        dtype=np.complex128,
    )

    error = float(
        np.max(
            np.abs(
                matrix.conj().T @ matrix
                - identity
            )
        )
    )

    require(
        np.isfinite(error)
        and error < 1.0e-9,
        f"{name}: greska unitarnosti {error}",
    )


def check_density(matrix, name):

    check_finite(
        matrix,
        name,
    )

    require(
        np.allclose(
            matrix,
            matrix.conj().T,
            atol=1.0e-10,
            rtol=1.0e-10,
        ),
        f"{name}: operator nije hermitski.",
    )

    trace = np.trace(
        matrix
    )

    require(
        abs(trace - 1.0) < 1.0e-9,
        f"{name}: trag nije jedan.",
    )

    eigenvalues = np.linalg.eigvalsh(
        matrix
    )

    require(
        float(eigenvalues.min()) >= -1.0e-9,
        f"{name}: operator nije pozitivno semidefinitan.",
    )


# =============================================================================
# CSV READER
# =============================================================================

def load_csv(path):

    if not path.is_file():

        raise FileNotFoundError(
            f"CSV nije pronadjen: {path}"
        )

    rows = []

    with path.open(
        "r",
        encoding="utf-8-sig",
    ) as stream:

        for line_number, line in enumerate(
            stream,
            start=1,
        ):

            line = line.strip()

            if not line:
                continue

            line = line.replace('"', "")

            fields = [
                field
                for field in re.split(
                    r"[,;\s]+",
                    line,
                )
                if field
            ]

            if len(fields) != DRAW_SIZE:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    f"pronadjeno {len(fields)} brojeva."
                )

            try:

                numbers = tuple(
                    int(field)
                    for field in fields
                )

            except ValueError as error:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "neispravan numericki zapis."
                ) from error

            if len(set(numbers)) != DRAW_SIZE:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "postoje duplikati."
                )

            if min(numbers) < 1 or max(numbers) > N_NUMBERS:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "brojevi moraju biti od 1 do 39."
                )

            rows.append(
                tuple(sorted(numbers))
            )

    draws = np.asarray(
        rows,
        dtype=np.int64,
    )

    require(
        len(draws) >= MIN_HISTORY,
        f"{path.name}: nedovoljna istorija.",
    )

    require(
        draws.shape == (len(draws), DRAW_SIZE),
        f"{path.name}: neispravan oblik CSV podataka.",
    )

    return draws


def encode_draws(draws):

    occupation = np.zeros(
        (len(draws), N_NUMBERS),
        dtype=np.int64,
    )

    occupation[
        np.arange(len(draws))[:, None],
        draws - 1,
    ] = 1

    require(
        np.all(
            occupation.sum(axis=1) == DRAW_SIZE
        ),
        "Neispravno kodiranje kombinacija.",
    )

    return occupation


# =============================================================================
# CANTOR NORMAL FORM
# =============================================================================
#
# Za svaki broj čuva se ordinal:
#
# alpha = omega^3*c3 + omega^2*c2 + omega*c1 + c0
#
# Koeficijenti su nenegativni celi brojevi.
#
# Novi završeni interval određuje član omega^k.
#
# Ordinalno sabiranje:
#
# alpha + omega^k
#
# briše koeficijente nivoa manjih od k,
# povećava koeficijent nivoa k,
# zadržava sve više nivoe.
#
# Primer:
#
# 1 + omega = omega
#
# omega + 1 = omega + 1
#
# =============================================================================

def interval_level(interval):

    require(
        interval >= 1,
        "Interval mora biti pozitivan.",
    )

    return int(
        np.searchsorted(
            LEVEL_BOUNDARIES,
            interval,
            side="right",
        )
    )


def ordinal_add(coefficients, level):

    require(
        0 <= level < N_LEVELS,
        "Neispravan ordinalni nivo.",
    )

    result = coefficients.copy()

    result[:level] = 0

    result[level] += 1

    return result


# =============================================================================
# ORDINAL HISTORY
# =============================================================================
#
# Tekuće čekanje je odvojeno od završenog intervala.
#
# Ne koristi se budući trenutak sledećeg pojavljivanja.
#
# Posmatrano stanje posle kola t služi za predikciju t+1.
#
# =============================================================================

def build_ordinal_history(occupation):

    n = len(occupation)

    coefficients = np.zeros(
        (
            n,
            N_NUMBERS,
            N_LEVELS,
        ),
        dtype=np.int64,
    )

    ages = np.zeros(
        (n, N_NUMBERS),
        dtype=np.int64,
    )

    levels = np.zeros(
        (n, N_NUMBERS),
        dtype=np.int64,
    )

    last_seen_history = np.empty(
        (n, N_NUMBERS),
        dtype=np.int64,
    )

    order = np.empty(
        (n, N_NUMBERS),
        dtype=np.int64,
    )

    current = np.zeros(
        (N_NUMBERS, N_LEVELS),
        dtype=np.int64,
    )

    last_seen = np.full(
        N_NUMBERS,
        -1,
        dtype=np.int64,
    )

    last_level = np.zeros(
        N_NUMBERS,
        dtype=np.int64,
    )

    number_indices = np.arange(
        N_NUMBERS,
        dtype=np.int64,
    )

    for t in range(n):

        selected = np.flatnonzero(
            occupation[t]
        )

        for number in selected:

            previous = int(
                last_seen[number]
            )

            if previous >= 0:

                interval = t - previous

                level = interval_level(
                    interval
                )

                current[
                    number,
                    :level,
                ] = 0

                current[
                    number,
                    level,
                ] += 1

                last_level[number] = level

            last_seen[number] = t

        age = np.where(
            last_seen >= 0,
            t - last_seen,
            t + 1,
        )

        coefficients[t] = current

        ages[t] = age

        levels[t] = last_level

        last_seen_history[t] = last_seen

        # Ordinalni zbir se formira od najstarijeg
        # poslednjeg pojavljivanja prema najnovijem.
        #
        # Za isti trenutak prvo ide niži ordinalni nivo.
        # Jednaki nivoi imaju jednaku ordinalnu ulogu.

        order[t] = np.lexsort(
            (
                number_indices,
                last_level,
                last_seen,
            )
        )

    require(
        np.all(coefficients >= 0),
        "Negativan Cantorov koeficijent.",
    )

    require(
        np.all(
            (levels >= 0)
            & (levels < N_LEVELS)
        ),
        "Neispravan ordinalni nivo.",
    )

    return OrdinalHistory(
        coefficients=coefficients,
        ages=ages,
        levels=levels,
        last_seen=last_seen_history,
        order=order,
    )


# =============================================================================
# QUANTUM ORDINAL EVOLUTION
# =============================================================================
#
# Četiri ordinalna nivoa predstavljaju četiri različite
# familije nekomutativnih kvantnih operatora.
#
# omega^3 -> RY
# omega^2 -> RXX
# omega^1 -> RZ
# omega^0 -> RYY
#
# Tekuće čekanje dobija poseban RX operator.
#
# Redosled je određen Cantorovom normalnom formom.
#
# =============================================================================

def apply_level_gate(
    circuit,
    level,
    angle,
):

    if level == 3:

        circuit.ry(
            angle,
            0,
        )

    elif level == 2:

        circuit.rxx(
            angle,
            0,
            1,
        )

    elif level == 1:

        circuit.rz(
            angle,
            0,
        )

    elif level == 0:

        circuit.ryy(
            angle,
            0,
            1,
        )

    elif level == 4:

        circuit.rx(
            angle,
            1,
        )

    else:

        raise ValueError(
            "Nepoznata kvantna ordinalna kapija."
        )


def coefficient_angles(
    coefficients,
    quantum_strength,
):

    values = coefficients.astype(
        np.float64
    )

    angles = (
        quantum_strength
        * 2.0
        * np.arctan(
            np.log1p(values)
        )
    )

    return angles


def waiting_angles(
    ages,
    age_strength,
):

    return (
        age_strength
        * 2.0
        * np.arctan(
            ages.astype(np.float64) / 5.0
        )
    )


def ordinal_circuit(
    coefficients,
    age,
    quantum_strength,
    age_strength,
):

    circuit = QuantumCircuit(
        TOTAL_QUBITS
    )

    circuit.h(0)

    circuit.ry(
        math.pi / 3.0,
        1,
    )

    angles = coefficient_angles(
        np.asarray(
            coefficients,
            dtype=np.float64,
        ),
        quantum_strength,
    )

    for level in (
        3,
        2,
        1,
        0,
    ):

        apply_level_gate(
            circuit,
            level,
            float(angles[level]),
        )

    age_angle = float(
        waiting_angles(
            np.asarray(
                age,
                dtype=np.float64,
            ),
            age_strength,
        )
    )

    apply_level_gate(
        circuit,
        4,
        age_angle,
    )

    circuit.cx(
        0,
        1,
    )

    circuit.h(0)

    return circuit


# =============================================================================
# QISKIT OPERATOR COMPILATION
# =============================================================================
#
# Svaka korišćena Pauli rotacija ima oblik:
#
# U(theta) = cos(theta/2)*I + sin(theta/2)*U(pi)
#
# Operator U(pi) dobija se iz stvarnog Qiskit kola.
#
# Ovaj oblik omogućava vektorizovanu simulaciju svih
# istorijskih kvantnih stanja bez ponovne konstrukcije
# istog kola za svaki broj i svako kolo.
#
# =============================================================================

def build_qiskit_operators():

    operators = {}

    for level in (
        0,
        1,
        2,
        3,
        4,
    ):

        circuit = QuantumCircuit(
            TOTAL_QUBITS
        )

        apply_level_gate(
            circuit,
            level,
            math.pi,
        )

        matrix = np.asarray(
            Operator(circuit).data,
            dtype=np.complex128,
        )

        check_unitary(
            matrix,
            f"Ordinal operator {level}",
        )

        operators[level] = matrix

    preparation = QuantumCircuit(
        TOTAL_QUBITS
    )

    preparation.h(0)

    preparation.ry(
        math.pi / 3.0,
        1,
    )

    initial = np.asarray(
        Statevector.from_instruction(
            preparation
        ).data,
        dtype=np.complex128,
    )

    final = QuantumCircuit(
        TOTAL_QUBITS
    )

    final.cx(
        0,
        1,
    )

    final.h(0)

    final_operator = np.asarray(
        Operator(final).data,
        dtype=np.complex128,
    )

    check_unitary(
        final_operator,
        "Final ordinal operator",
    )

    return (
        operators,
        initial,
        final_operator,
    )


def evolve_rotation_batch(
    states,
    operator,
    angles,
):

    half = 0.5 * angles

    cosine = np.cos(
        half
    )[:, None]

    sine = np.sin(
        half
    )[:, None]

    transformed = (
        states @ operator.T
    )

    return (
        cosine * states
        + sine * transformed
    )


def quantum_history_states(
    history,
    quantum_strength,
    age_strength,
    compiled,
    end=None,
):

    operators, initial, final_operator = compiled

    if end is None:
        end = len(history.ages)

    require(
        1 <= end <= len(history.ages),
        "Neispravna granica kvantne istorije.",
    )

    result = np.empty(
        (
            end,
            N_NUMBERS,
            HILBERT_DIM,
        ),
        dtype=np.complex128,
    )

    for start in range(
        0,
        end,
        BATCH_SIZE,
    ):

        stop = min(
            start + BATCH_SIZE,
            end,
        )

        coefficients = history.coefficients[
            start:stop
        ].reshape(
            -1,
            N_LEVELS,
        )

        ages = history.ages[
            start:stop
        ].reshape(-1)

        angles = coefficient_angles(
            coefficients,
            quantum_strength,
        )

        states = np.broadcast_to(
            initial,
            (
                len(coefficients),
                HILBERT_DIM,
            ),
        ).copy()

        for level in (
            3,
            2,
            1,
            0,
        ):

            states = evolve_rotation_batch(
                states,
                operators[level],
                angles[:, level],
            )

        age_angles = waiting_angles(
            ages,
            age_strength,
        )

        states = evolve_rotation_batch(
            states,
            operators[4],
            age_angles,
        )

        states = (
            states @ final_operator.T
        )

        norms = np.sum(
            np.abs(states) ** 2,
            axis=1,
        )

        require(
            np.allclose(
                norms,
                1.0,
                atol=1.0e-9,
                rtol=1.0e-9,
            ),
            "Ordinalna kvantna evolucija nije normalizovana.",
        )

        states /= np.sqrt(
            norms
        )[:, None]

        result[start:stop] = states.reshape(
            stop - start,
            N_NUMBERS,
            HILBERT_DIM,
        )

    check_finite(
        result,
        "Quantum history states",
    )

    return result


# =============================================================================
# DIRECT QISKIT NEXT
# =============================================================================

def direct_qiskit_next(
    history,
    parameters,
):

    result = np.empty(
        (
            N_NUMBERS,
            HILBERT_DIM,
        ),
        dtype=np.complex128,
    )

    for number in range(N_NUMBERS):

        circuit = ordinal_circuit(
            history.coefficients[
                -1,
                number,
            ],
            history.ages[
                -1,
                number,
            ],
            parameters.quantum_strength,
            parameters.age_strength,
        )

        initial = Statevector.from_int(
            0,
            HILBERT_DIM,
        )

        evolved = initial.evolve(
            circuit
        )

        amplitudes = np.asarray(
            evolved.data,
            dtype=np.complex128,
        )

        norm = float(
            np.sum(
                np.abs(amplitudes) ** 2
            )
        )

        require(
            abs(norm - 1.0) < 1.0e-9,
            "NEXT kvantno stanje nije normalizovano.",
        )

        result[number] = (
            amplitudes / math.sqrt(norm)
        )

    return result


# =============================================================================
# ORDINAL ABSORPTION
# =============================================================================
#
# Neka je S uređena sedmorka ordinalnih članova:
#
# omega^k1 + omega^k2 + ... + omega^k7
#
# Član i ostaje u Cantorovoj normalnoj formi ako desno
# od njega ne postoji član strogo višeg nivoa.
#
# Obrada zdesna nalevo daje egzaktno pravilo:
#
# retained = current_level >= maximum_right_level
#
# =============================================================================

def ordinal_roles(
    levels,
    order,
    targets,
):

    require(
        levels.shape == order.shape
        and levels.shape == targets.shape,
        "Neuskladjene dimenzije ordinalnih uloga.",
    )

    batch, size = levels.shape

    retained = np.zeros(
        (batch, size),
        dtype=np.float64,
    )

    absorbed = np.zeros_like(
        retained
    )

    maximum = np.full(
        batch,
        -1,
        dtype=np.int64,
    )

    rows = np.arange(
        batch
    )

    for position in range(
        size - 1,
        -1,
        -1,
    ):

        indices = order[
            :,
            position,
        ]

        selected = (
            targets[
                rows,
                indices,
            ] > 0
        )

        local_levels = levels[
            rows,
            indices,
        ]

        survives = (
            selected
            & (local_levels >= maximum)
        )

        removed = (
            selected
            & (local_levels < maximum)
        )

        retained[
            rows,
            indices,
        ] = survives

        absorbed[
            rows,
            indices,
        ] = removed

        maximum = np.where(
            selected,
            np.maximum(
                maximum,
                local_levels,
            ),
            maximum,
        )

    require(
        np.allclose(
            retained + absorbed,
            targets,
            atol=0.0,
            rtol=0.0,
        ),
        "Ordinalne uloge ne pokrivaju celu kombinaciju.",
    )

    return retained, absorbed


# =============================================================================
# STRUCTURAL ROLE EXPOSURE
# =============================================================================
#
# Za kandidata i broje se članovi višeg nivoa desno
# od njega u ordinalnom redosledu.
#
# Ako ih ima h, broj mogućih izbora preostalih šest
# članova bez njegovog potiskivanja je:
#
# C(38-h, 6)
#
# Ova kombinatorna mera ispravlja različitu dostupnost
# zadržanih i potisnutih uloga.
#
# =============================================================================

def role_exposure(
    levels,
    order,
):

    batch, size = levels.shape

    require(
        size >= DRAW_SIZE,
        "Premalo kandidata za ordinalnu izlozenost.",
    )

    denominator = float(
        math.comb(
            size - 1,
            DRAW_SIZE - 1,
        )
    )

    lookup = np.zeros(
        size,
        dtype=np.float64,
    )

    for higher in range(size):

        available = (
            size - 1 - higher
        )

        if available >= DRAW_SIZE - 1:

            lookup[higher] = (
                math.comb(
                    available,
                    DRAW_SIZE - 1,
                )
                / denominator
            )

    retained = np.zeros(
        (batch, size),
        dtype=np.float64,
    )

    counts = np.zeros(
        (batch, N_LEVELS),
        dtype=np.int64,
    )

    rows = np.arange(
        batch
    )

    for position in range(
        size - 1,
        -1,
        -1,
    ):

        indices = order[
            :,
            position,
        ]

        current_levels = levels[
            rows,
            indices,
        ]

        higher = np.zeros(
            batch,
            dtype=np.int64,
        )

        for level in range(N_LEVELS):

            higher += (
                counts[:, level]
                * (level > current_levels)
            )

        retained[
            rows,
            indices,
        ] = lookup[higher]

        counts[
            rows,
            current_levels,
        ] += 1

    absorbed = (
        1.0 - retained
    )

    require(
        np.all(retained >= 0.0)
        and np.all(retained <= 1.0),
        "Neispravna ordinalna izlozenost.",
    )

    return retained, absorbed


# =============================================================================
# QUANTUM DENSITY MEMORY
# =============================================================================
#
# rho = sum_i a_i |psi_i><psi_i| / sum_i a_i
#
# Čuvaju se kompleksni vandijagonalni elementi.
# Time relativne faze učestvuju u predikciji.
#
# =============================================================================

def density_operator(
    states,
    weights,
):

    flat_states = states.reshape(
        -1,
        HILBERT_DIM,
    )

    flat_weights = weights.reshape(
        -1
    ).astype(np.float64)

    require(
        len(flat_states) == len(flat_weights),
        "Neuskladjeni elementi kvantne memorije.",
    )

    total = float(
        flat_weights.sum()
    )

    require(
        total > EPS,
        "Prazna kvantna memorija.",
    )

    weighted = (
        flat_states
        * flat_weights[:, None]
    )

    density = (
        weighted.T
        @ flat_states.conj()
    ) / total

    density = (
        density
        + density.conj().T
    ) * 0.5

    trace = float(
        np.trace(density).real
    )

    require(
        trace > EPS,
        "Nulta norma kvantne memorije.",
    )

    density /= trace

    check_density(
        density,
        "Quantum ordinal density",
    )

    return density


def fit_quantum_memory(
    states,
    occupation,
    history_end,
    roles,
    exposures,
):

    require(
        2 <= history_end <= len(states),
        "Neispravna granica kvantne memorije.",
    )

    available = states[
        :history_end - 1
    ]

    retained_roles = roles[0][
        :history_end - 1
    ]

    absorbed_roles = roles[1][
        :history_end - 1
    ]

    retained_exposure = exposures[0][
        :history_end - 1
    ]

    absorbed_exposure = exposures[1][
        :history_end - 1
    ]

    require(
        np.array_equal(
            retained_roles + absorbed_roles,
            occupation[1:history_end],
        ),
        "Neuskladjeni ciljevi ordinalne memorije.",
    )

    retained_reference = density_operator(
        available,
        retained_exposure,
    )

    retained_memory = density_operator(
        available,
        retained_roles,
    )

    if float(absorbed_exposure.sum()) > EPS:

        absorbed_reference = density_operator(
            available,
            absorbed_exposure,
        )

    else:

        absorbed_reference = (
            retained_reference.copy()
        )

    if float(absorbed_roles.sum()) > EPS:

        absorbed_memory = density_operator(
            available,
            absorbed_roles,
        )

    else:

        # Bez opaženog potiskivanja ta grana
        # daje neutralan prediktivni odnos.

        absorbed_memory = (
            absorbed_reference.copy()
        )

    return QuantumMemory(
        retained=retained_memory,
        absorbed=absorbed_memory,
        retained_reference=retained_reference,
        absorbed_reference=absorbed_reference,
        transitions=history_end - 1,
    )


# =============================================================================
# QUANTUM EXPECTATION VALUES
# =============================================================================
#
# p = <psi|rho|psi>
#
# Prediktivni skor poredi istorijsku kvantnu memoriju
# sa kvantnom memorijom dostupnih ordinalnih uloga.
#
# =============================================================================

def quantum_expectation(
    states,
    density,
):

    values = np.einsum(
        "...i,ij,...j->...",
        states.conj(),
        density,
        states,
        optimize=True,
    )

    require(
        float(
            np.max(
                np.abs(values.imag)
            )
        ) < 1.0e-9,
        "Kompleksna Bornova verovatnoca.",
    )

    probabilities = values.real

    require(
        np.min(probabilities) >= -1.0e-9
        and np.max(probabilities) <= 1.0 + 1.0e-9,
        "Neispravna kvantna verovatnoca.",
    )

    return np.clip(
        probabilities,
        0.0,
        1.0,
    )


def quantum_scores(
    states,
    memory,
):

    retained = quantum_expectation(
        states,
        memory.retained,
    )

    retained_reference = quantum_expectation(
        states,
        memory.retained_reference,
    )

    absorbed = quantum_expectation(
        states,
        memory.absorbed,
    )

    absorbed_reference = quantum_expectation(
        states,
        memory.absorbed_reference,
    )

    retained_scores = (
        np.log1p(retained)
        - np.log1p(retained_reference)
    )

    absorbed_scores = (
        np.log1p(absorbed)
        - np.log1p(absorbed_reference)
    )

    check_finite(
        retained_scores,
        "Retained quantum scores",
    )

    check_finite(
        absorbed_scores,
        "Absorbed quantum scores",
    )

    return (
        retained_scores,
        absorbed_scores,
    )


def predictive_weights(
    retained_scores,
    absorbed_scores,
    memory_power,
    absorption_power,
):

    retained_log = (
        memory_power * retained_scores
    )

    absorbed_log = (
        memory_power
        * absorption_power
        * absorbed_scores
    )

    # Zajednička konstanta se uklanja iz oba kanala.
    # Svaka kombinacija uvek sadrži tačno sedam članova.

    offset = np.maximum(
        np.max(
            retained_log,
            axis=-1,
            keepdims=True,
        ),
        np.max(
            absorbed_log,
            axis=-1,
            keepdims=True,
        ),
    )

    retained_weights = np.exp(
        retained_log - offset
    )

    absorbed_weights = np.exp(
        absorbed_log - offset
    )

    require(
        np.all(retained_weights > 0.0)
        and np.all(absorbed_weights > 0.0),
        "Neispravne ordinalne mase.",
    )

    return (
        retained_weights,
        absorbed_weights,
    )


# =============================================================================
# EXACT ORDINAL PARTITION
# =============================================================================
#
# Z = sum_(|S|=7) product_(i in S) w_i(role_i(S))
#
# Uloga svakog člana zavisi od ostalih izabranih članova.
#
# Obrada se odvija zdesna nalevo.
#
# DP[k,m]:
#
# k = broj izabranih članova
# m = najveći ordinalni nivo desno
#
# Prazno stanje koristi m = 0.
# Nivo 0 se zadržava i u praznom stanju.
#
# =============================================================================

def exact_partition_batch(
    retained_weights,
    absorbed_weights,
    levels,
    order,
    required=DRAW_SIZE,
):

    require(
        retained_weights.shape
        == absorbed_weights.shape
        == levels.shape
        == order.shape,
        "Neispravne dimenzije ordinalne particije.",
    )

    batch, size = levels.shape

    require(
        0 <= required <= size,
        "Nemoguca ordinalna kardinalnost.",
    )

    dp = np.zeros(
        (
            batch,
            required + 1,
            N_LEVELS,
        ),
        dtype=np.float64,
    )

    dp[:, 0, 0] = 1.0

    rows = np.arange(
        batch
    )

    for position in range(
        size - 1,
        -1,
        -1,
    ):

        indices = order[
            :,
            position,
        ]

        local_levels = levels[
            rows,
            indices,
        ]

        retained = retained_weights[
            rows,
            indices,
        ]

        absorbed = absorbed_weights[
            rows,
            indices,
        ]

        # Neizabrani član zadržava prethodno stanje.

        updated = dp.copy()

        if required == 0:

            dp = updated
            continue

        for maximum in range(N_LEVELS):

            source = dp[
                :,
                :required,
                maximum,
            ]

            survives = (
                local_levels >= maximum
            )

            weight = np.where(
                survives,
                retained,
                absorbed,
            )

            destination = np.maximum(
                local_levels,
                maximum,
            )

            contribution = (
                source * weight[:, None]
            )

            # Svaki red ima sopstveni odredišni nivo.

            updated[
                rows,
                1:,
                destination,
            ] += contribution

        dp = updated

    partition = dp[
        :,
        required,
        :,
    ].sum(axis=1)

    require(
        np.all(partition > 0.0),
        "Nulta ordinalna particija.",
    )

    check_finite(
        partition,
        "Ordinal partition",
    )

    return partition


# =============================================================================
# INDEPENDENT ORDINAL NORMALIZATION
# =============================================================================
#
# Nezavisna implementacija sa eksplicitnim rečnikom stanja.
#
# =============================================================================

def independent_partition(
    retained_weights,
    absorbed_weights,
    levels,
    order,
    required=DRAW_SIZE,
):

    current = {
        (0, -1): 1.0
    }

    for index in order[::-1]:

        index = int(index)

        level = int(
            levels[index]
        )

        following = dict(
            current
        )

        for (
            count,
            maximum,
        ), mass in current.items():

            if count >= required:
                continue

            if level >= maximum:

                weight = retained_weights[
                    index
                ]

            else:

                weight = absorbed_weights[
                    index
                ]

            key = (
                count + 1,
                max(maximum, level),
            )

            following[key] = (
                following.get(key, 0.0)
                + mass * weight
            )

        current = following

    return float(
        sum(
            mass
            for (count, maximum), mass
            in current.items()
            if count == required
        )
    )


# =============================================================================
# DIRECT ORDINAL MASS
# =============================================================================

def direct_log_mass(
    numbers,
    retained_weights,
    absorbed_weights,
    levels,
    order,
):

    selected = {
        number - 1
        for number in numbers
    }

    maximum = -1

    score = 0.0

    retained_numbers = []
    absorbed_numbers = []

    for raw_index in order[::-1]:

        index = int(
            raw_index
        )

        if index not in selected:
            continue

        level = int(
            levels[index]
        )

        if level >= maximum:

            score += math.log(
                retained_weights[index]
            )

            retained_numbers.append(
                index + 1
            )

        else:

            score += math.log(
                absorbed_weights[index]
            )

            absorbed_numbers.append(
                index + 1
            )

        maximum = max(
            maximum,
            level,
        )

    return (
        float(score),
        tuple(sorted(retained_numbers)),
        tuple(sorted(absorbed_numbers)),
    )


# =============================================================================
# EVALUATION
# =============================================================================

def prepare_evaluation(
    states,
    memory,
    history,
    occupation,
    target_start,
    target_end,
):

    require(
        1 <= target_start < target_end <= len(occupation),
        "Neispravne granice evaluacije.",
    )

    section = slice(
        target_start - 1,
        target_end - 1,
    )

    retained_scores, absorbed_scores = quantum_scores(
        states[section],
        memory,
    )

    return Evaluation(
        retained_scores=retained_scores,
        absorbed_scores=absorbed_scores,
        levels=history.levels[section],
        order=history.order[section],
        targets=occupation[
            target_start:target_end
        ],
    )


def evaluate_nll(
    evaluation,
    memory_power,
    absorption_power,
    target_roles=None,
):

    retained_weights, absorbed_weights = predictive_weights(
        evaluation.retained_scores,
        evaluation.absorbed_scores,
        memory_power,
        absorption_power,
    )

    if target_roles is None:

        target_roles = ordinal_roles(
            evaluation.levels,
            evaluation.order,
            evaluation.targets,
        )

    retained_roles, absorbed_roles = target_roles

    log_mass = (
        np.sum(
            retained_roles
            * np.log(retained_weights),
            axis=1,
        )
        + np.sum(
            absorbed_roles
            * np.log(absorbed_weights),
            axis=1,
        )
    )

    partition = exact_partition_batch(
        retained_weights,
        absorbed_weights,
        evaluation.levels,
        evaluation.order,
    )

    log_probability = (
        log_mass - np.log(partition)
    )

    check_finite(
        log_probability,
        "Ordinal log probability",
    )

    require(
        np.all(
            log_probability <= 1.0e-8
        ),
        "Verovatnoca kombinacije je veca od jedan.",
    )

    return float(
        -np.mean(log_probability)
    )


# =============================================================================
# CHRONOLOGICAL VALIDATION
# =============================================================================

def select_parameters(
    history,
    occupation,
    roles,
    exposures,
    compiled,
    train_end,
    validation_end,
):

    best_parameters = None
    best_nll = float("inf")

    validation_roles = (
        roles[0][
            train_end - 1:
            validation_end - 1
        ],
        roles[1][
            train_end - 1:
            validation_end - 1
        ],
    )

    for quantum_strength in QUANTUM_STRENGTHS:

        for age_strength in AGE_STRENGTHS:

            states = quantum_history_states(
                history,
                quantum_strength,
                age_strength,
                compiled,
                end=validation_end,
            )

            memory = fit_quantum_memory(
                states,
                occupation,
                train_end,
                roles,
                exposures,
            )

            evaluation = prepare_evaluation(
                states,
                memory,
                history,
                occupation,
                train_end,
                validation_end,
            )

            for memory_power in MEMORY_POWERS:

                for absorption_power in ABSORPTION_POWERS:

                    nll = evaluate_nll(
                        evaluation,
                        memory_power,
                        absorption_power,
                        target_roles=validation_roles,
                    )

                    if nll < best_nll:

                        best_nll = nll

                        best_parameters = Parameters(
                            quantum_strength=quantum_strength,
                            age_strength=age_strength,
                            memory_power=memory_power,
                            absorption_power=absorption_power,
                        )

    require(
        best_parameters is not None
        and np.isfinite(best_nll),
        "Validacija nije pronasla ispravan model.",
    )

    return (
        best_parameters,
        best_nll,
    )


# =============================================================================
# UNCONSTRAINED ORDINAL MAP
# =============================================================================
#
# Za svako stanje čuva se najveća moguća log-masa.
#
# Moguće je zabraniti pojedinačne brojeve.
# To omogućava egzaktno grananje pri traženju
# maksimuma sa ograničenjem uzastopnih brojeva.
#
# =============================================================================

def ordinal_map_subproblem(
    retained_logs,
    absorbed_logs,
    levels,
    order,
    forbidden=0,
    required=DRAW_SIZE,
):

    current = {
        (0, -1): (
            0.0,
            (),
        )
    }

    for raw_index in order[::-1]:

        index = int(
            raw_index
        )

        if forbidden & (1 << index):
            continue

        number = index + 1

        level = int(
            levels[index]
        )

        following = dict(
            current
        )

        for (
            count,
            maximum,
        ), (
            score,
            selected,
        ) in current.items():

            if count >= required:
                continue

            if level >= maximum:

                local = retained_logs[
                    index
                ]

            else:

                local = absorbed_logs[
                    index
                ]

            key = (
                count + 1,
                max(
                    maximum,
                    level,
                ),
            )

            candidate_score = float(
                score + local
            )

            candidate_numbers = tuple(
                sorted(
                    selected + (number,)
                )
            )

            existing = following.get(
                key
            )

            if existing is None:

                following[key] = (
                    candidate_score,
                    candidate_numbers,
                )

            elif candidate_score > existing[0]:

                following[key] = (
                    candidate_score,
                    candidate_numbers,
                )

            elif (
                candidate_score == existing[0]
                and candidate_numbers < existing[1]
            ):

                following[key] = (
                    candidate_score,
                    candidate_numbers,
                )

        current = following

    candidates = [
        value
        for (count, maximum), value
        in current.items()
        if count == required
    ]

    if not candidates:
        return None

    score, numbers = min(
        candidates,
        key=lambda item: (
            -item[0],
            item[1],
        ),
    )

    return (
        float(score),
        numbers,
    )


# =============================================================================
# CONSECUTIVE NUMBERS
# =============================================================================

def first_forbidden_run(
    numbers,
    max_run=MAX_CONSECUTIVE,
):

    if not numbers:
        return ()

    current = [
        numbers[0]
    ]

    for number in numbers[1:]:

        if number == current[-1] + 1:

            current.append(
                number
            )

        else:

            current = [
                number
            ]

        if len(current) > max_run:

            return tuple(
                current
            )

    return ()


def longest_run(numbers):

    if not numbers:
        return 0

    best = 1
    current = 1

    for previous, following in zip(
        numbers,
        numbers[1:],
    ):

        if following == previous + 1:

            current += 1

        else:

            current = 1

        best = max(
            best,
            current,
        )

    return best


# =============================================================================
# EXACT CONSTRAINED GLOBAL MAP
# =============================================================================
#
# Podproblem vraća tačnu gornju granicu za sve kombinacije
# koje poštuju trenutni skup zabranjenih elemenata.
#
# Ako maksimum sadrži pet uzastopnih brojeva,
# svako dozvoljeno rešenje mora izostaviti najmanje
# jedan broj iz tog niza.
#
# Grananjem na svih pet mogućnosti čuva se globalni optimum.
#
# =============================================================================

def exact_global_map(
    retained_weights,
    absorbed_weights,
    levels,
    order,
    required=DRAW_SIZE,
    max_run=MAX_CONSECUTIVE,
):

    require(
        np.all(retained_weights > 0.0)
        and np.all(absorbed_weights > 0.0),
        "MAP zahteva pozitivne mase.",
    )

    retained_logs = np.log(
        retained_weights
    )

    absorbed_logs = np.log(
        absorbed_weights
    )

    initial = ordinal_map_subproblem(
        retained_logs,
        absorbed_logs,
        levels,
        order,
        forbidden=0,
        required=required,
    )

    require(
        initial is not None,
        "Ordinalni MAP nema dostupno resenje.",
    )

    initial_score, initial_numbers = initial

    queue = [
        (
            -initial_score,
            initial_numbers,
            0,
        )
    ]

    visited = {
        0
    }

    while queue:

        negative_score, numbers, forbidden = (
            heapq.heappop(
                queue
            )
        )

        score = -negative_score

        conflict = first_forbidden_run(
            numbers,
            max_run,
        )

        if not conflict:

            return (
                numbers,
                float(score),
                initial_numbers,
                float(initial_score),
            )

        for number in conflict:

            updated_forbidden = (
                forbidden
                | (1 << (number - 1))
            )

            if updated_forbidden in visited:
                continue

            visited.add(
                updated_forbidden
            )

            remaining = (
                len(levels)
                - updated_forbidden.bit_count()
            )

            if remaining < required:
                continue

            candidate = ordinal_map_subproblem(
                retained_logs,
                absorbed_logs,
                levels,
                order,
                forbidden=updated_forbidden,
                required=required,
            )

            if candidate is None:
                continue

            candidate_score, candidate_numbers = candidate

            heapq.heappush(
                queue,
                (
                    -candidate_score,
                    candidate_numbers,
                    updated_forbidden,
                ),
            )

    raise RuntimeError(
        "Ne postoji dozvoljena ordinalna kombinacija."
    )


# =============================================================================
# NEXT PREDICTION
# =============================================================================

def predict_next(
    history,
    states,
    memory,
    parameters,
):

    # Direktna Qiskit evolucija svih 39 kandidata.

    next_states = direct_qiskit_next(
        history,
        parameters,
    )

    require(
        np.allclose(
            next_states,
            states[-1],
            atol=1.0e-9,
            rtol=1.0e-9,
        ),
        "Direktna i vektorizovana Qiskit evolucija se razlikuju.",
    )

    retained_scores, absorbed_scores = quantum_scores(
        next_states,
        memory,
    )

    retained_weights, absorbed_weights = predictive_weights(
        retained_scores,
        absorbed_scores,
        parameters.memory_power,
        parameters.absorption_power,
    )

    levels = history.levels[-1].copy()

    order = history.order[-1].copy()

    # -------------------------------------------------------------------------
    # Dve nezavisne normalizacije.
    # -------------------------------------------------------------------------

    partition = float(
        exact_partition_batch(
            retained_weights[None, :],
            absorbed_weights[None, :],
            levels[None, :],
            order[None, :],
        )[0]
    )

    independent = independent_partition(
        retained_weights,
        absorbed_weights,
        levels,
        order,
    )

    require(
        math.isclose(
            partition,
            independent,
            rel_tol=1.0e-9,
            abs_tol=1.0e-10,
        ),
        "Ordinalne normalizacije se ne slazu.",
    )

    (
        numbers,
        score,
        free_numbers,
        free_score,
    ) = exact_global_map(
        retained_weights,
        absorbed_weights,
        levels,
        order,
    )

    require(
        len(numbers) == DRAW_SIZE,
        "NEXT nema sedam brojeva.",
    )

    require(
        len(set(numbers)) == DRAW_SIZE,
        "NEXT sadrzi duplikate.",
    )

    require(
        min(numbers) >= 1
        and max(numbers) <= N_NUMBERS,
        "NEXT je izvan dozvoljenog opsega.",
    )

    require(
        longest_run(numbers) <= MAX_CONSECUTIVE,
        "NEXT sadrzi vise od cetiri uzastopna broja.",
    )

    require(
        score <= free_score + 1.0e-9,
        "Ograniceni maksimum je veci od neogranicenog.",
    )

    (
        direct_score,
        retained_numbers,
        absorbed_numbers,
    ) = direct_log_mass(
        numbers,
        retained_weights,
        absorbed_weights,
        levels,
        order,
    )

    require(
        math.isclose(
            score,
            direct_score,
            rel_tol=1.0e-10,
            abs_tol=1.0e-10,
        ),
        "Direktna i MAP ordinalna masa se razlikuju.",
    )

    require(
        len(retained_numbers)
        + len(absorbed_numbers)
        == DRAW_SIZE,
        "Neispravna ordinalna dekompozicija.",
    )

    log_probability = (
        score - math.log(partition)
    )

    require(
        np.isfinite(log_probability)
        and log_probability <= 1.0e-8,
        "Neispravna NEXT log-verovatnoca.",
    )

    if DETAILS:

        print(
            "Retained:",
            format_numbers(retained_numbers),
        )

        print(
            "Absorbed:",
            format_numbers(absorbed_numbers),
        )

        print(
            "Partition:",
            partition,
        )

    return (
        numbers,
        retained_weights,
        absorbed_weights,
        levels,
        order,
        log_probability,
        free_numbers,
    )


# =============================================================================
# CHRONOLOGICAL SPLIT
# =============================================================================

def chronological_boundaries(n):

    train_end = int(
        n * TRAIN_FRACTION
    )

    validation_end = int(
        n
        * (
            TRAIN_FRACTION
            + VALIDATION_FRACTION
        )
    )

    require(
        2 < train_end < validation_end < n,
        "Neispravna hronoloska podela.",
    )

    return (
        train_end,
        validation_end,
    )


# =============================================================================
# PROCESS SINGLE CSV
# =============================================================================

def process_file(
    path,
    compiled,
):

    draws = load_csv(
        path
    )

    occupation = encode_draws(
        draws
    )

    n = len(draws)

    train_end, validation_end = (
        chronological_boundaries(
            n
        )
    )

    history = build_ordinal_history(
        occupation
    )

    # Svaki istorijski ulaz prethodi svom ciljnom kolu.

    roles = ordinal_roles(
        history.levels[:-1],
        history.order[:-1],
        occupation[1:],
    )

    exposures = role_exposure(
        history.levels[:-1],
        history.order[:-1],
    )

    # -------------------------------------------------------------------------
    # 1. Hronološka validacija.
    # -------------------------------------------------------------------------

    parameters, validation_nll = select_parameters(
        history,
        occupation,
        roles,
        exposures,
        compiled,
        train_end,
        validation_end,
    )

    # -------------------------------------------------------------------------
    # 2. Kvantna evolucija sa zaključanim parametrima.
    # -------------------------------------------------------------------------

    states = quantum_history_states(
        history,
        parameters.quantum_strength,
        parameters.age_strength,
        compiled,
    )

    # -------------------------------------------------------------------------
    # 3. Nezavisni test.
    # -------------------------------------------------------------------------

    test_memory = fit_quantum_memory(
        states,
        occupation,
        validation_end,
        roles,
        exposures,
    )

    test_evaluation = prepare_evaluation(
        states,
        test_memory,
        history,
        occupation,
        validation_end,
        n,
    )

    test_nll = evaluate_nll(
        test_evaluation,
        parameters.memory_power,
        parameters.absorption_power,
    )

    require(
        np.isfinite(test_nll),
        f"{path.name}: neispravan TEST NLL.",
    )

    # -------------------------------------------------------------------------
    # 4. Završno učenje na celoj istoriji.
    # -------------------------------------------------------------------------

    final_memory = fit_quantum_memory(
        states,
        occupation,
        n,
        roles,
        exposures,
    )

    require(
        final_memory.transitions == n - 1,
        "Nisu obradjeni svi istorijski prelazi.",
    )

    # -------------------------------------------------------------------------
    # 5. NEXT.
    # -------------------------------------------------------------------------

    (
        numbers,
        retained_weights,
        absorbed_weights,
        levels,
        order,
        log_probability,
        free_numbers,
    ) = predict_next(
        history,
        states,
        final_memory,
        parameters,
    )

    memory_signature = np.concatenate(
        (
            final_memory.retained.reshape(-1),
            final_memory.absorbed.reshape(-1),
            final_memory.retained_reference.reshape(-1),
            final_memory.absorbed_reference.reshape(-1),
        )
    )

    if DETAILS:

        print()
        print(path.name)
        print("Kola:", n)
        print("Trening:", train_end)
        print("Validacija:", validation_end - train_end)
        print("Test:", n - validation_end)
        print("Prelazi:", final_memory.transitions)
        print("Quantum strength:", parameters.quantum_strength)
        print("Age strength:", parameters.age_strength)
        print("Memory power:", parameters.memory_power)
        print("Absorption power:", parameters.absorption_power)
        print("NEXT log P:", log_probability)
        print("Unconstrained MAP:", format_numbers(free_numbers))

    return Result(
        filename=path.name,
        validation_nll=validation_nll,
        test_nll=test_nll,
        next_numbers=numbers,
        parameters=parameters,
        retained_weights=retained_weights.copy(),
        absorbed_weights=absorbed_weights.copy(),
        levels=levels.copy(),
        order=order.copy(),
        memory_signature=memory_signature,
        history=draws.copy(),
        next_log_probability=log_probability,
        unconstrained_next=free_numbers,
    )


# =============================================================================
# INTERNAL CHECK: CANTOR NORMAL FORM
# =============================================================================

def check_cantor_normal_form():

    zero = np.zeros(
        N_LEVELS,
        dtype=np.int64,
    )

    one = ordinal_add(
        zero,
        0,
    )

    omega = ordinal_add(
        zero,
        1,
    )

    one_plus_omega = ordinal_add(
        one,
        1,
    )

    omega_plus_one = ordinal_add(
        omega,
        0,
    )

    require(
        np.array_equal(
            one_plus_omega,
            omega,
        ),
        "Ordinalna relacija 1 + omega nije ispravna.",
    )

    require(
        not np.array_equal(
            one_plus_omega,
            omega_plus_one,
        ),
        "Ordinalno sabiranje je izgubilo nekomutativnost.",
    )

    example = np.array(
        [5, 3, 2, 1],
        dtype=np.int64,
    )

    result = ordinal_add(
        example,
        2,
    )

    require(
        np.array_equal(
            result,
            np.array(
                [0, 0, 3, 1],
                dtype=np.int64,
            ),
        ),
        "Cantorova apsorpcija nije ispravna.",
    )


# =============================================================================
# INTERNAL CHECK: CHRONOLOGICAL CAUSALITY
# =============================================================================

def check_temporal_causality():

    occupation = np.zeros(
        (80, N_NUMBERS),
        dtype=np.int64,
    )

    for t in range(len(occupation)):

        indices = (
            7 * t
            + 5 * np.arange(DRAW_SIZE)
        ) % N_NUMBERS

        occupation[t, indices] = 1

    full = build_ordinal_history(
        occupation
    )

    for cutoff in (
        1,
        7,
        12,
        23,
        50,
        75,
    ):

        partial = build_ordinal_history(
            occupation[:cutoff]
        )

        for name in (
            "coefficients",
            "ages",
            "levels",
            "last_seen",
            "order",
        ):

            require(
                np.array_equal(
                    getattr(partial, name),
                    getattr(full, name)[:cutoff],
                ),
                "Buduci podaci menjaju ordinalnu istoriju.",
            )


# =============================================================================
# INTERNAL CHECK: QUANTUM EVOLUTION
# =============================================================================

def check_quantum_evolution(compiled):

    occupation = np.zeros(
        (50, N_NUMBERS),
        dtype=np.int64,
    )

    for t in range(len(occupation)):

        indices = (
            11 * t
            + 4 * np.arange(DRAW_SIZE)
        ) % N_NUMBERS

        occupation[t, indices] = 1

    history = build_ordinal_history(
        occupation
    )

    parameters = Parameters(
        quantum_strength=1.15,
        age_strength=0.85,
        memory_power=1.0,
        absorption_power=1.0,
    )

    batch = quantum_history_states(
        history,
        parameters.quantum_strength,
        parameters.age_strength,
        compiled,
    )

    direct = direct_qiskit_next(
        history,
        parameters,
    )

    require(
        np.allclose(
            batch[-1],
            direct,
            atol=1.0e-9,
            rtol=1.0e-9,
        ),
        "Vektorizovana i direktna Qiskit evolucija se razlikuju.",
    )

    first = QuantumCircuit(
        TOTAL_QUBITS
    )

    first.ry(
        0.73,
        0,
    )

    first.rxx(
        1.17,
        0,
        1,
    )

    second = QuantumCircuit(
        TOTAL_QUBITS
    )

    second.rxx(
        1.17,
        0,
        1,
    )

    second.ry(
        0.73,
        0,
    )

    first_operator = Operator(
        first
    ).data

    second_operator = Operator(
        second
    ).data

    difference = float(
        np.max(
            np.abs(
                first_operator
                - second_operator
            )
        )
    )

    require(
        difference > 1.0e-6,
        "Kvantni operatori su izgubili nekomutativnost.",
    )


# =============================================================================
# INTERNAL CHECK: ORDINAL ROLES
# =============================================================================

def check_ordinal_roles():

    levels = np.array(
        [
            [0, 2, 1, 3, 0, 2, 1],
        ],
        dtype=np.int64,
    )

    order = np.arange(
        7,
        dtype=np.int64,
    )[None, :]

    targets = np.ones(
        (1, 7),
        dtype=np.int64,
    )

    retained, absorbed = ordinal_roles(
        levels,
        order,
        targets,
    )

    expected = np.array(
        [
            [0, 0, 0, 1, 0, 1, 1],
        ],
        dtype=np.float64,
    )

    require(
        np.array_equal(
            retained,
            expected,
        ),
        "Pogresna ordinalna apsorpcija.",
    )

    require(
        np.array_equal(
            retained + absorbed,
            targets,
        ),
        "Pogresna dekompozicija ordinalnih uloga.",
    )


# =============================================================================
# INTERNAL CHECK: EXACT ENUMERATION
# =============================================================================

def check_exact_distribution():

    size = 12

    positions = np.arange(
        size,
        dtype=np.float64,
    )

    retained_weights = (
        0.35
        + np.sin(
            0.37 * positions + 0.11
        ) ** 2
    )

    absorbed_weights = (
        0.42
        + np.cos(
            0.29 * positions + 0.17
        ) ** 2
    )

    levels = np.array(
        [
            0, 3, 1, 2, 0, 3,
            2, 1, 0, 2, 3, 1,
        ],
        dtype=np.int64,
    )

    order = np.array(
        [
            5, 1, 8, 3, 0, 11,
            6, 9, 4, 7, 2, 10,
        ],
        dtype=np.int64,
    )

    partition = float(
        exact_partition_batch(
            retained_weights[None, :],
            absorbed_weights[None, :],
            levels[None, :],
            order[None, :],
        )[0]
    )

    independent = independent_partition(
        retained_weights,
        absorbed_weights,
        levels,
        order,
    )

    brute_partition = 0.0

    brute_free = -np.inf
    brute_constrained = -np.inf

    for numbers in combinations(
        range(1, size + 1),
        DRAW_SIZE,
    ):

        score, retained, absorbed = direct_log_mass(
            numbers,
            retained_weights,
            absorbed_weights,
            levels,
            order,
        )

        brute_partition += math.exp(
            score
        )

        brute_free = max(
            brute_free,
            score,
        )

        if longest_run(numbers) <= MAX_CONSECUTIVE:

            brute_constrained = max(
                brute_constrained,
                score,
            )

    require(
        math.isclose(
            partition,
            brute_partition,
            rel_tol=1.0e-9,
            abs_tol=1.0e-9,
        ),
        "Ordinalna particija nije jednaka enumeraciji.",
    )

    require(
        math.isclose(
            independent,
            brute_partition,
            rel_tol=1.0e-9,
            abs_tol=1.0e-9,
        ),
        "Nezavisna normalizacija nije ispravna.",
    )

    (
        numbers,
        score,
        free_numbers,
        free_score,
    ) = exact_global_map(
        retained_weights,
        absorbed_weights,
        levels,
        order,
    )

    require(
        math.isclose(
            score,
            brute_constrained,
            rel_tol=1.0e-9,
            abs_tol=1.0e-9,
        ),
        "Ograniceni ordinalni MAP nije ispravan.",
    )

    require(
        math.isclose(
            free_score,
            brute_free,
            rel_tol=1.0e-9,
            abs_tol=1.0e-9,
        ),
        "Neograniceni ordinalni MAP nije ispravan.",
    )


# =============================================================================
# INTERNAL CHECK: BOUNDARY CASES
# =============================================================================

def check_boundary_cases():

    size = 12

    weights = np.ones(
        size,
        dtype=np.float64,
    )

    levels = np.zeros(
        size,
        dtype=np.int64,
    )

    order = np.arange(
        size,
        dtype=np.int64,
    )

    for required in (
        0,
        1,
        3,
        7,
        12,
    ):

        partition = float(
            exact_partition_batch(
                weights[None, :],
                weights[None, :],
                levels[None, :],
                order[None, :],
                required=required,
            )[0]
        )

        expected = float(
            math.comb(
                size,
                required,
            )
        )

        require(
            math.isclose(
                partition,
                expected,
                rel_tol=1.0e-10,
                abs_tol=1.0e-10,
            ),
            "Neispravna granicna normalizacija.",
        )

    # Namerno najjača nedozvoljena kombinacija.

    strong = np.ones(
        size,
        dtype=np.float64,
    )

    strong[:7] = 3.0

    (
        numbers,
        score,
        free_numbers,
        free_score,
    ) = exact_global_map(
        strong,
        strong,
        levels,
        order,
    )

    require(
        free_numbers == (
            1, 2, 3, 4, 5, 6, 7
        ),
        "Pogresan neograniceni granicni maksimum.",
    )

    require(
        longest_run(numbers) <= MAX_CONSECUTIVE,
        "Grananje nije uklonilo nedozvoljeni niz.",
    )

    require(
        math.isclose(
            score,
            6.0 * math.log(3.0),
            rel_tol=1.0e-10,
            abs_tol=1.0e-10,
        ),
        "Grananje nije pronaslo najbolji dozvoljeni maksimum.",
    )


def run_internal_checks(compiled):

    check_cantor_normal_form()

    check_temporal_causality()

    check_quantum_evolution(
        compiled
    )

    check_ordinal_roles()

    check_exact_distribution()

    check_boundary_cases()


# =============================================================================
# DUPLICATE NEXT DIAGNOSTICS
# =============================================================================

def check_duplicate_results(results):

    for first, second in combinations(
        results,
        2,
    ):

        if first.next_numbers != second.next_numbers:
            continue

        same_history = np.array_equal(
            first.history,
            second.history,
        )

        memory_difference = float(
            np.max(
                np.abs(
                    first.memory_signature
                    - second.memory_signature
                )
            )
        )

        retained_difference = float(
            np.max(
                np.abs(
                    first.retained_weights
                    - second.retained_weights
                )
            )
        )

        absorbed_difference = float(
            np.max(
                np.abs(
                    first.absorbed_weights
                    - second.absorbed_weights
                )
            )
        )

        same_levels = np.array_equal(
            first.levels,
            second.levels,
        )

        same_order = np.array_equal(
            first.order,
            second.order,
        )

        print()
        print("PROVERA ISTOG NEXT REZULTATA")
        print(first.filename)
        print(second.filename)

        if same_history:

            print("Ulazne istorije su identicne.")

        elif (
            memory_difference < 1.0e-11
            and retained_difference < 1.0e-11
            and absorbed_difference < 1.0e-11
            and same_levels
            and same_order
        ):

            print("Razlicite istorije daju isti model.")
            print("Proveriti degeneraciju ordinalne memorije.")

        elif (
            retained_difference < 1.0e-11
            and absorbed_difference < 1.0e-11
            and same_levels
            and same_order
        ):

            print("Razlicite memorije daju iste izlazne mase.")

        else:

            print("Razlicite ordinalne ili kvantne mase.")
            print("Zajednicki MAP maksimum.")

        if DETAILS:

            print(
                "Memory difference:",
                memory_difference,
            )

            print(
                "Retained difference:",
                retained_difference,
            )

            print(
                "Absorbed difference:",
                absorbed_difference,
            )

            print("Same levels:", same_levels)
            print("Same order:", same_order)


# =============================================================================
# OUTPUT
# =============================================================================

def format_numbers(numbers):

    return " ".join(
        f"{number:02d}"
        for number in numbers
    )


def print_header():

    print("=" * 66)
    print("Quantum Transfinite Ordinal Hierarchy V1")
    print("Cantor Normal Form | Noncommutative Evolution")
    print("Qiskit 2 Qubits | Dual Quantum Density Memory")
    print("Ordinal Absorption | Exact Global MAP")
    print("=" * 66)


def print_result(result):

    print()

    print(result.filename)

    print(
        f"VALIDACIJA | NLL {result.validation_nll:.8f}"
    )

    print(
        f"TEST       | NLL {result.test_nll:.8f}"
    )

    print(
        f"NEXT       | {format_numbers(result.next_numbers)}"
    )


# =============================================================================
# MAIN
# =============================================================================

def main():

    print_header()

    require(
        len(FILES) == 3,
        "Potrebna su tacno tri CSV fajla.",
    )

    require(
        len(set(FILES)) == 3,
        "CSV putanje moraju biti razlicite.",
    )

    for path in FILES:

        if not path.is_file():

            raise FileNotFoundError(
                f"CSV nije pronadjen: {path}"
            )

    compiled = build_qiskit_operators()

    run_internal_checks(
        compiled
    )

    results = []

    for path in FILES:

        result = process_file(
            path,
            compiled,
        )

        results.append(
            result
        )

        print_result(
            result
        )

    require(
        len(results) == 3,
        "Nisu obradjena sva tri CSV fajla.",
    )

    check_duplicate_results(
        results
    )

    print()
    print("=" * 66)


if __name__ == "__main__":

    main()



"""
==================================================================
Quantum Transfinite Ordinal Hierarchy V1
Cantor Normal Form | Noncommutative Evolution
Qiskit 2 Qubits | Dual Quantum Density Memory
Ordinal Absorption | Exact Global MAP
==================================================================

loto7_4744_k103.csv
VALIDACIJA | NLL 16.54864350
TEST       | NLL 16.54863811
NEXT       | 03 09 10 18 30 33 34

loto7_4744_k103_loto_2994.csv
VALIDACIJA | NLL 16.54864448
TEST       | NLL 16.54863727
NEXT       | 17 18 25 30 33 37 39

loto7_4744_k103_loto_plus_1750.csv
VALIDACIJA | NLL 16.54784391
TEST       | NLL 16.55221887
NEXT       | 12 14 16 20 22 25 30

==================================================================
"""



"""
Iz transfinitne hijerarhije izdvajam ordinalnu aritmetiku i Cantorovu normalnu formu.

Nekomutativnost ordinalnog sabiranja:
\[
1+\omega=\omega
\]
\[
\omega+1\neq\omega
\]
Redosled događaja menja rezultat. 

Za moj NEXT:
- Svaki broj dobija hijerarhijsku memoriju istorijskih pojavljivanja.
- Intervali između pojavljivanja određuju ordinalne nivoe.
- Događaj višeg nivoa može potisnuti prethodne niže nivoe.
- Nekomutativne Qiskit operacije čuvaju značaj redosleda događaja.
- Interferencija ordinalnih nivoa određuje zajedničku prediktivnu raspodelu.
Koristim konačnu računarsku reprezentaciju ordinalne aritmetike.

Razdvojam završene intervale od tekućeg čekanja da buduće izvlačenje ne utiče na sopstvenu predikciju.


- Cantorova normalna forma sa četiri ordinalna nivoa.
- Nekomutativna kvantna evolucija kroz Qiskit.
- Dve kvantne memorije za zadržane i potisnute ordinalne članove.
- Zajednička raspodela sedmorke zasnovana na ordinalnom sabiranju.
- Egzaktna normalizacija i globalni MAP.
Kvantno prediktivno jezgro bez klasičnog ML regresora. 
Klasični deo izračunava ordinalnu reprezentaciju, procenjuje operatore gustine i dekodira kombinaciju.


Ordinalna apsorpcija. Isti broj može dobiti različitu prediktivnu masu u dve različite sedmorke, zavisno od ordinalnih nivoa i redosleda ostalih izabranih brojeva.

Četiri nivoa i granice intervala predstavljaju moju konačnu adaptaciju transfinitne hijerarhije. 
Ugrađene su provere nekomutativnosti, Cantorove apsorpcije, Qiskit amplituda, normalizacije i globalnog maksimuma.
"""

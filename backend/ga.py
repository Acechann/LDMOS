from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

from model import LdmosPredictor


PARAMETER_NAMES = ["Lgate", "Tox", "Ndrift", "Lfox", "Tfox"]
PERFORMANCE_NAMES = ["击穿电压退化率"]


@dataclass
class OptimizationConfig:
    objective_metric: str
    objective_direction: str
    ranges: Dict[str, Tuple[float, float]]
    constraints: Dict[str, Tuple[float | None, float | None]]
    population_size: int = 40
    generations: int = 50
    crossover_rate: float = 0.8
    mutation_rate: float = 0.15
    top_k: int = 5


def run_optimization(config: OptimizationConfig, predictor: LdmosPredictor) -> List[Dict[str, object]]:
    population = [_random_individual(config.ranges) for _ in range(config.population_size)]
    evaluated: List[Dict[str, object]] = []

    for _ in range(config.generations):
        evaluated = [_evaluate(individual, config, predictor) for individual in population]
        evaluated.sort(key=lambda item: item["fitness"], reverse=True)

        elites = [
            _params_to_list(item["params"])
            for item in evaluated[: max(2, config.population_size // 5)]
        ]
        next_population = elites[:2]

        while len(next_population) < config.population_size:
            parent_a = _tournament(evaluated)
            parent_b = _tournament(evaluated)
            child = _crossover(parent_a, parent_b, config.crossover_rate)
            child = _mutate(child, config.ranges, config.mutation_rate)
            next_population.append(child)

        population = next_population

    evaluated = [_evaluate(individual, config, predictor) for individual in population]
    evaluated.sort(key=lambda item: item["fitness"], reverse=True)

    feasible = [item for item in evaluated if item["satisfiesConstraints"]]
    candidates = feasible if feasible else evaluated
    return candidates[: config.top_k]


def _random_individual(ranges: Dict[str, Tuple[float, float]]) -> List[float]:
    return [random.uniform(*ranges[name]) for name in PARAMETER_NAMES]


def _params_to_list(params: Dict[str, float]) -> List[float]:
    return [params[name] for name in PARAMETER_NAMES]


def _evaluate(
    individual: Sequence[float],
    config: OptimizationConfig,
    predictor: LdmosPredictor,
) -> Dict[str, object]:
    prediction = predictor.predict(individual).to_dict()
    objective_value = prediction[config.objective_metric]
    score = -objective_value if config.objective_direction == "min" else objective_value
    penalty = _constraint_penalty(prediction, config.constraints)

    params = {
        PARAMETER_NAMES[index]: round(value, 6)
        for index, value in enumerate(individual)
    }

    return {
        "params": params,
        "prediction": prediction,
        "fitness": round(score - penalty, 6),
        "objectiveDirection": config.objective_direction,
        "objectiveValue": round(objective_value, 6),
        "satisfiesConstraints": penalty == 0,
    }


def _constraint_penalty(
    prediction: Dict[str, float],
    constraints: Dict[str, Tuple[float | None, float | None]],
) -> float:
    penalty = 0.0

    for metric, (min_value, max_value) in constraints.items():
        value = prediction[metric]
        if min_value is not None and value < min_value:
            penalty += abs(min_value - value) * 1000.0
        if max_value is not None and value > max_value:
            penalty += abs(value - max_value) * 1000.0

    return penalty


def _tournament(evaluated: List[Dict[str, object]], size: int = 3) -> Dict[str, float]:
    contenders = random.sample(evaluated, min(size, len(evaluated)))
    winner = max(contenders, key=lambda item: item["fitness"])
    return dict(winner["params"])


def _crossover(
    parent_a: Dict[str, float],
    parent_b: Dict[str, float],
    crossover_rate: float,
) -> List[float]:
    if random.random() > crossover_rate:
        return [parent_a[name] for name in PARAMETER_NAMES]

    alpha = random.random()
    return [
        alpha * parent_a[name] + (1.0 - alpha) * parent_b[name]
        for name in PARAMETER_NAMES
    ]


def _mutate(
    individual: Sequence[float],
    ranges: Dict[str, Tuple[float, float]],
    mutation_rate: float,
) -> List[float]:
    mutated = list(individual)

    for index, name in enumerate(PARAMETER_NAMES):
        if random.random() < mutation_rate:
            lower, upper = ranges[name]
            width = upper - lower
            mutated[index] += random.gauss(0.0, width * 0.08)
            mutated[index] = min(upper, max(lower, mutated[index]))

    return mutated

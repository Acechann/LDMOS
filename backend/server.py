from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Tuple
from urllib.parse import unquote

from ga import PARAMETER_NAMES, PERFORMANCE_NAMES, OptimizationConfig, run_optimization
from model import LdmosPredictor


ROOT = Path(__file__).resolve().parent.parent
FRONTEND_DIR = ROOT / "frontend"
PREDICTOR = LdmosPredictor()


class RequestHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        path = unquote(self.path.split("?", 1)[0])
        if path == "/":
            path = "/index.html"

        file_path = (FRONTEND_DIR / path.lstrip("/")).resolve()
        if not str(file_path).startswith(str(FRONTEND_DIR.resolve())):
            self._send_json({"error": "Invalid path"}, status=400)
            return

        if not file_path.exists() or not file_path.is_file():
            self._send_json({"error": "Not found"}, status=404)
            return

        content = file_path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", _content_type(file_path))
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def do_POST(self) -> None:
        if self.path != "/api/optimize":
            self._send_json({"error": "Not found"}, status=404)
            return

        try:
            payload = self._read_json()
            config = _parse_config(payload)
            results = run_optimization(config, PREDICTOR)
            self._send_json({"results": results})
        except ValueError as exc:
            self._send_json({"error": str(exc)}, status=400)
        except Exception as exc:
            self._send_json({"error": f"Server error: {exc}"}, status=500)

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _read_json(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        raw_body = self.rfile.read(length).decode("utf-8")
        if not raw_body:
            raise ValueError("Request body is empty")
        return json.loads(raw_body)

    def _send_json(self, payload: Dict[str, Any], status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def _parse_config(payload: Dict[str, Any]) -> OptimizationConfig:
    objective_metric = str(payload.get("objectiveMetric", "击穿电压退化率"))
    objective_direction = str(payload.get("objectiveDirection", "min"))

    if objective_metric not in PERFORMANCE_NAMES:
        raise ValueError("Invalid objective metric")
    if objective_direction not in {"min", "max"}:
        raise ValueError("Invalid objective direction")

    ranges = _parse_ranges(payload.get("ranges", {}))
    constraints = _parse_constraints(payload.get("constraints", {}))

    return OptimizationConfig(
        objective_metric=objective_metric,
        objective_direction=objective_direction,
        ranges=ranges,
        constraints=constraints,
        population_size=_parse_int(payload.get("populationSize", 40), "populationSize", 2, 500),
        generations=_parse_int(payload.get("generations", 50), "generations", 1, 1000),
        crossover_rate=_parse_float(payload.get("crossoverRate", 0.8), "crossoverRate", 0.0, 1.0),
        mutation_rate=_parse_float(payload.get("mutationRate", 0.15), "mutationRate", 0.0, 1.0),
        top_k=_parse_int(payload.get("topK", 5), "topK", 1, 50),
    )


def _parse_ranges(raw_ranges: Dict[str, Any]) -> Dict[str, Tuple[float, float]]:
    ranges: Dict[str, Tuple[float, float]] = {}
    for name in PARAMETER_NAMES:
        raw_range = raw_ranges.get(name)
        if not isinstance(raw_range, dict):
            raise ValueError(f"Missing range for {name}")

        lower = _parse_float(raw_range.get("min"), f"{name}.min")
        upper = _parse_float(raw_range.get("max"), f"{name}.max")
        if lower >= upper:
            raise ValueError(f"{name} min must be less than max")
        ranges[name] = (lower, upper)

    return ranges


def _parse_constraints(raw_constraints: Dict[str, Any]) -> Dict[str, Tuple[float | None, float | None]]:
    constraints: Dict[str, Tuple[float | None, float | None]] = {}
    for metric in PERFORMANCE_NAMES:
        raw_constraint = raw_constraints.get(metric, {})
        if not isinstance(raw_constraint, dict):
            continue

        min_value = _optional_float(raw_constraint.get("min"), f"{metric}.min")
        max_value = _optional_float(raw_constraint.get("max"), f"{metric}.max")
        if min_value is not None and max_value is not None and min_value > max_value:
            raise ValueError(f"{metric} constraint min must not exceed max")
        if min_value is not None or max_value is not None:
            constraints[metric] = (min_value, max_value)

    return constraints


def _parse_int(value: Any, label: str, minimum: int, maximum: int) -> int:
    parsed = int(value)
    if parsed < minimum or parsed > maximum:
        raise ValueError(f"{label} must be between {minimum} and {maximum}")
    return parsed


def _parse_float(value: Any, label: str, minimum: float | None = None, maximum: float | None = None) -> float:
    if value is None or value == "":
        raise ValueError(f"{label} is required")
    parsed = float(value)
    if minimum is not None and parsed < minimum:
        raise ValueError(f"{label} must be at least {minimum}")
    if maximum is not None and parsed > maximum:
        raise ValueError(f"{label} must be at most {maximum}")
    return parsed


def _optional_float(value: Any, label: str) -> float | None:
    if value is None or value == "":
        return None
    return _parse_float(value, label)


def _content_type(file_path: Path) -> str:
    suffix = file_path.suffix.lower()
    if suffix == ".html":
        return "text/html; charset=utf-8"
    if suffix == ".css":
        return "text/css; charset=utf-8"
    if suffix == ".js":
        return "application/javascript; charset=utf-8"
    return "application/octet-stream"


def main() -> None:
    server = ThreadingHTTPServer(("127.0.0.1", 8000), RequestHandler)
    print("LDMOS optimizer running at http://127.0.0.1:8000")
    server.serve_forever()


if __name__ == "__main__":
    main()


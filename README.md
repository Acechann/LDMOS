# LDMOS Genetic Algorithm Optimization Demo

This is a minimal runnable prototype for an LDMOS optimization display system.

## Run

```powershell
python .\backend\server.py
```

Then open:

```text
http://127.0.0.1:8000
```

## Current scope

- Frontend: objective input, parameter ranges, constraint ranges, GA settings, and a run button.
- Backend: `/api/optimize` endpoint, genetic algorithm, and a replaceable model predictor interface.
- Model: `backend/model.py` currently contains a demo response surface. Replace `LdmosPredictor.predict()` with the trained AI model call later.

# AdaptiveModelFlows

**Generalized adaptive CFD–LSTM pipeline** for accelerating OpenFOAM simulations using POD (Proper Orthogonal Decomposition) and LSTM networks.

Developed at **ModelFLOWs-UPM** (Universidad Politécnica de Madrid) as part of the MSc thesis:
> *Optimización de códigos adaptativos CFD-LSTM para la aceleración de simulaciones de flujo urbano en OpenFOAM* — M. Navarro Huarte (2025)

Based on the original work by [X. Zou et al. (2025)](https://arxiv.org/abs/2505.01531).

---

## What this does

The pipeline alternates blocks of high-fidelity CFD simulation (OpenFOAM) with blocks of POD-DL prediction (LSTM), achieving arbitrarily long simulation horizons at a fraction of the computational cost:

```
OpenFOAM [T₀→T₁] → SVD + train LSTM → predict [T₁→T₂] → OpenFOAM [T₂-δt→T₃] → ...
```

**Key improvement over the original code:** all parameters are centralised in a single `config.yaml` file — no need to edit shell scripts or Python source code.

---

## Repository structure

```
AdaptiveModelFlows/
├── config.yaml                        ← single configuration file (edit this)
├── pyPseudo_Adaptive_parallel/
│   ├── directorpython.py              ← orchestrator (replaces coupleFixed.sh)
│   ├── main_code.py                   ← main ML entry point
│   ├── field_read_write.py            ← OpenFOAM field I/O
│   ├── load_data.py
│   ├── forecasting_and_uq.py
│   ├── SensorsLCSVD.py
│   ├── SensorsLCSVD_manual_multiprocessing.py
│   └── Forecasting/
│       ├── nn_lstm.py                 ← LSTM architecture
│       ├── model_trainer.py
│       ├── preprocessing.py
│       └── training_inference_module.py
└── cylinder_Re300/                    ← tutorial OpenFOAM case (Re=300)
    ├── 0/                             ← initial conditions
    ├── constant/                      ← mesh and physical properties
    └── system/                        ← controlDict, decomposeParDict, ...
```

---

## Quick start

### 1. Install dependencies

```bash
python3 -m venv ~/envs/cfd_ml
source ~/envs/cfd_ml/bin/activate
pip install torch numpy scipy matplotlib pyyaml psutil
```

### 2. Generate CFD snapshots (or use existing ones)

Run the cylinder case in OpenFOAM to generate snapshots, or use your own pre-computed data.

```bash
cd cylinder_Re300/
blockMesh && decomposePar
mpirun -np 4 foamRun -parallel
reconstructPar
```

### 3. Configure `config.yaml`

The only file you need to edit. Key fields:

```yaml
parametros_entorno:
  ENV_CONDA:    "/path/to/your/python"   # your virtual environment
  N_PROCESOS:   4                        # CPU cores
  SOLO_PYTHON:  true                     # true = ML only (data already computed)

parametros_flujo:
  START_TIME_SP: 100.0   # start of available snapshots
  MID_TIME_SP:   200.0   # end of training data
  END_TIME_SP:   300.0   # end of prediction

parametros_caso:
  CASE_NAME: "cylinder_Re300"
  VARIABLES: ["U", "p"]

parametros_svd:
  NUM_MODES: 10      # POD modes to retain (r₀)

parametros_lstm:
  INP_SEQ:  8        # input window length (L snapshots)
  EPOCHS:   1000

parametros_rutas:
  CFD_DIR: "/path/to/cylinder_Re300"
```

### 4. Run

```bash
cd /path/to/cylinder_Re300/
python pyPseudo_Adaptive_parallel/directorpython.py
```

Logs are written to `log_py_*.txt`. Predicted fields appear as standard OpenFOAM time directories and can be opened directly with **ParaView**.

---

## Full adaptive loop (OpenFOAM + ML)

Set `SOLO_PYTHON: false` to run the coupled loop where OpenFOAM and the ML module alternate automatically:

```yaml
parametros_entorno:
  SOLO_PYTHON: false

parametros_flujo:
  INITIAL_TIME:      0
  TIME_PERIOD_OF:    0.9    # OF simulates 0.9 s per round
  TIME_PERIOD_PY:    0.1    # ML predicts 0.1 s per round
  TIME_AHEAD:        0.015  # overlap (5 snapshots)
  NUM_ITERATIONS:    3
```

---

## Citation

If you use this code, please cite:

```bibtex
@article{Zou2025,
  author  = {Zou, Xiangrui and others},
  title   = {Adaptive prediction combining OpenFOAM and Python code},
  year    = {2025},
  url     = {https://arxiv.org/abs/2505.01531}
}
```

```
M. Navarro Huarte, X. Zou, S. Le Clainche Martínez.
Generalized adaptive CFD-LSTM pipeline. ModelFLOWs-UPM, 2025.
https://github.com/mikelnavarrohuarte/AdaptiveModelFlows
```

---

## License

MIT License — see [LICENSE](LICENSE) for details.

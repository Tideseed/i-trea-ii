# Environment records

| file | what |
|---|---|
| `cuopt2608.freeze.txt` | the phase-1 environment (repository `.venv`, cuOpt 26.08.0): every result up to D-033 |
| `cuopt2610.freeze.txt` | the cuOpt 26.10 environment of [D-034](../../vault/50-decisions/) (`~/venvs/itrea-cuopt2610`) |
| `cuopt2610-constraints.txt` | the constraints it was built with: the phase-1 versions of every non-RAPIDS package, `cuda-toolkit` 13.0.3.0 |

Rebuild the 26.10 environment (binary wheels only, no source builds):

```bash
uv venv --python 3.12 ~/venvs/itrea-cuopt2610
uv pip install --python ~/venvs/itrea-cuopt2610/bin/python --extra-index-url https://pypi.nvidia.com --only-binary :all: \
  -c tools/env/cuopt2610-constraints.txt "cuopt-cu13==26.10.0" "cupy-cuda13x==14.2.0" numpy==2.4.6 scipy==1.18.1 \
  highspy==1.15.1 pyscipopt==6.2.1 pyyaml==6.0.3 pandas==3.0.3 pyarrow==23.0.1 numba==0.64.0 redis==8.1.0 \
  matplotlib==3.11.2 pytest==9.1.1 hypothesis==6.168.1
uv pip install --python ~/venvs/itrea-cuopt2610/bin/python --no-deps -e .
~/venvs/itrea-cuopt2610/bin/python tools/cuopt_api_check.py          # CPU only
```

Only cuOpt's own stack differs between the two: rmm / raft / kvikio / cudf, cuda-bindings 13.4.2 → 13.4.4, and the CUDA 13.0
libraries as pip wheels, at the system's versions (NVRTC 13.0.88). Run a 26.10 job set with the 26.10 interpreter: jobs carry
`cuopt: "26.10"`, and the pool refuses any other installed version.

# LIMS-FL: Filtering Malicious Updates Before Aggregation in Federated Learning

## Setup (one-time)
Linux/Mac: `bash setup.sh`   |   Windows: `setup.bat`
(Creates a `.venv` virtual environment, installs `requirements.txt`, and runs tests)

## Usage
    source .venv/bin/activate          # Windows: .venv\Scripts\activate
    python demo.py --attack sign_flip --task text  # round-wise accept/reject + demo.png
    python demo.py --attack backdoor --non-iid
    python experiments.py all          # results/*.json (~12 min on 2 CPUs)

## What's New
- Per-layer normalisation (`PerLayerCheck`) and count sketch (`sketch.py`, `FLGuard(sketch_k=256)`)
- 3 model families (`tasks.py`): image MLP, text embedding-bag, audio 1D-CNN, all using the same detector configuration
- Baselines (`baselines.py`): FedAvg, median, trimmed mean, Krum
- `experiments.py` (all thesis experiments), `make_figures.py`, `build_thesis.py` (thesis PDF)

## Structure
- `lims_fl/math_utils.py`  : Delta, norm, median, cosine, robust z-score (MAD)
- `lims_fl/checks.py`      : integrity, norm, direction, layerwise, and loss checks
- `lims_fl/trust.py`       : asymmetric trust score
- `lims_fl/aggregate.py`   : norm clipping + weighted FedAvg
- `lims_fl/guard.py`       : ties everything together (`FLGuard`)
- `lims_fl/adapters.py`    : PyTorch <-> framework (`requirements-torch.txt`)
- `lims_fl/attacks.py`, `model.py`, `data.py`, `simulate.py` : NumPy simulation
- `tests/test_math.py`     : math tests (worked example, gradient check)

## Adding a Custom Check
    from lims_fl import FLGuard, Check
    class MyCheck(Check):
        def run(self, ctx):             # ctx.U = updates, ctx.ids = client ids
            return {client_id: "reason"}
    guard.add_check(MyCheck())

## Known Limitations
- Backdoor detection drops on Non-IID data (~10-24% detection); median/trimmed mean achieve better ASR there.
- Models are small and text/audio data is synthetic; the PyTorch adapter is untested.
- Assumes fewer than 50% attackers. Not tested against adaptive attackers.

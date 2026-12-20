# FLGuard: federated learning mein aggregation se pehle malicious updates filter karna

## Setup (ek baar)
Linux/Mac: `bash setup.sh`   |   Windows: `setup.bat`
(venv `.venv` banata hai, `requirements.txt` install karta hai, tests chalata hai)

## Chalana
    source .venv/bin/activate          # Windows: .venv\Scripts\activate
    python demo.py --attack sign_flip --task text  # round-wise accept/reject + demo.png
    python demo.py --attack backdoor --non-iid
    python experiments.py all          # results/*.json (lagbhag 12 min, 2 CPU)

## Naya kya hai
- per-layer normalisation (`PerLayerCheck`) aur count sketch (`sketch.py`, `FLGuard(sketch_k=256)`)
- 3 model families (`tasks.py`): image MLP, text embedding-bag, audio 1D-CNN, sab ek hi detector config par
- baselines (`baselines.py`): FedAvg, median, trimmed mean, Krum
- `experiments.py` (saare thesis experiments), `make_figures.py`, `build_thesis.py` (thesis PDF)

## Structure
- flguard/math_utils.py  : Delta, norm, median, cosine, robust z-score (MAD)
- flguard/checks.py      : integrity, norm, direction, layerwise, loss checks
- flguard/trust.py       : asymmetric trust score
- flguard/aggregate.py   : norm clipping + weighted FedAvg
- flguard/guard.py       : sab jodta hai (FLGuard)
- flguard/adapters.py    : PyTorch <-> framework (requirements-torch.txt)
- flguard/attacks.py, model.py, data.py, simulate.py : NumPy simulation
- tests/test_math.py     : math ke tests (worked example, gradient check)

## Apna check jodna
    from flguard import FLGuard, Check
    class MyCheck(Check):
        def run(self, ctx):             # ctx.U = updates, ctx.ids = client ids
            return {client_id: "reason"}
    guard.add_check(MyCheck())

## Known limits
Non-IID data mein backdoor kam pakda jaata hai (detect ~10-24%); wahan median/trimmed mean ka ASR behtar hai.
Models chhote hain aur text/audio data synthetic hai; PyTorch adapter test nahi hua.
Attackers 50% se kam maane gaye hain. Adaptive attacker par test nahi hua.

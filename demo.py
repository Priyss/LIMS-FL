"""Conference demo: round-wise Accept/Reject aur accuracy graph.

python demo.py --attack sign_flip
"""
import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from flguard.attacks import ATTACKS
from flguard.simulate import run


def show(r, bad, rep, acc, *_):
    if r < 3:
        print(f"\nRound {r + 1}: accepted {len(rep.accepted)}, rejected {len(rep.rejected)}, accuracy {acc:.1%}")
        for c, why in rep.rejected.items():
            print(f"  client {c:2d} [{'malicious' if c in bad else 'HONEST'}] {', '.join(why)}")


p = argparse.ArgumentParser()
p.add_argument("--attack", choices=ATTACKS, default="sign_flip")
p.add_argument("--non-iid", action="store_true")
p.add_argument("--task", choices=["image", "text", "audio"], default="image")
a = p.parse_args()
no = run(a.attack, "fedavg", not a.non_iid, task=a.task)
yes = run(a.attack, "guard", not a.non_iid, task=a.task, on_round=show)
plt.plot(no["history"], label="FedAvg (no defense)")
plt.plot(yes["history"], label="FLGuard")
plt.xlabel("Round")
plt.ylabel("Test accuracy")
plt.title(f"Attack: {a.attack}, 30% malicious")
plt.legend()
plt.savefig("demo.png", dpi=200)
print(f"\nFinal accuracy: no defense {no['acc']:.1%} | FLGuard {yes['acc']:.1%}\nGraph: demo.png")

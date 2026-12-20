"""Asymmetric trust: bharosa dheere banta hai, jaldi tootta hai.

pass: t <- t + gain * (1 - t)
fail: t <- penalty * t
"""


class TrustTracker:
    def __init__(self, gain=0.1, penalty=0.5, min_trust=0.4):
        self.gain, self.penalty, self.min_trust = gain, penalty, min_trust
        self.scores = {}

    def update(self, cid, passed):
        t = self.scores.get(cid, 1.0)
        t = t + self.gain * (1 - t) if passed else self.penalty * t
        self.scores[cid] = t
        return t

    def trusted(self, cid):
        return self.scores.get(cid, 1.0) >= self.min_trust

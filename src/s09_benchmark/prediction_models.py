import math
import pickle

import numpy as np

from src.s09_benchmark.model_inputs import fill_inputs, learn_filling

KINDS = ("logistic", "boosting")


def draw_settings(kind, space, number, seed):
    rng = np.random.default_rng(seed)
    found = []
    for _ in range(int(number)):
        one = {}
        for name, values in space[kind].items():
            if isinstance(values, dict):
                one[name] = float(math.exp(rng.uniform(math.log(values["low"]), math.log(values["high"]))))
            else:
                one[name] = values[int(rng.integers(len(values)))]
        found.append(one)
    return found


def make_estimator(kind, settings, seed):
    if kind == "logistic":
        from sklearn.linear_model import LogisticRegression

        return LogisticRegression(C=settings["C"], max_iter=2000, tol=1e-5)
    if kind == "boosting":
        from sklearn.ensemble import HistGradientBoostingClassifier

        return HistGradientBoostingClassifier(
            learning_rate=settings["learning_rate"],
            max_leaf_nodes=int(settings["max_leaf_nodes"]),
            min_samples_leaf=int(settings["min_samples_leaf"]),
            l2_regularization=settings["l2_regularization"],
            max_iter=int(settings["max_iter"]),
            early_stopping=False,
            random_state=int(seed),
        )
    raise ValueError(f"model: choose from {', '.join(KINDS)}")


class Model:
    def __init__(self, kind, settings, names, seed):
        self.kind, self.settings, self.names, self.seed = kind, dict(settings), list(names), int(seed)
        self.filled = self.scale = self.fitted = self.isotonic = None

    def prepare(self, X):
        X = fill_inputs(X, self.filled)
        if self.scale is not None:
            low, high, middle, spread = self.scale
            X = (np.clip(X, low, high) - middle) / spread
        return X

    def fit(self, X, y, w, series, training, never_hours, clip, middles=None):
        self.filled = learn_filling(series, self.names, training, X, never_hours, middles)
        X = fill_inputs(X, self.filled)
        if self.kind == "logistic":
            low, high = np.quantile(X, clip[0], axis=0), np.quantile(X, clip[1], axis=0)
            Xc = np.clip(X, low, high)
            middle, spread = Xc.mean(0), Xc.std(0)
            spread = np.where(spread > 0, spread, 1)
            self.scale = (
                low.astype(np.float32),
                high.astype(np.float32),
                middle.astype(np.float32),
                spread.astype(np.float32),
            )
            X = (Xc - middle) / spread
        self.fitted = make_estimator(self.kind, self.settings, self.seed)
        if len(np.unique(y)) < 2:
            raise ValueError("the training rows have only one class")
        self.fitted.fit(X, y.astype(int), sample_weight=w)
        return self

    def score(self, X):
        if not len(X):
            return np.zeros(0)
        return self.fitted.predict_proba(self.prepare(X))[:, 1]

    def recalibrate(self, raw, y, w=None):
        from sklearn.isotonic import IsotonicRegression

        if len(np.unique(y)) < 2:
            self.isotonic = None
            return self
        self.isotonic = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(
            raw, y.astype(float), sample_weight=w
        )
        return self

    def risk(self, raw):
        return self.isotonic.predict(raw) if self.isotonic is not None and len(raw) else np.asarray(raw)

    def save(self, path):
        with open(path, "wb") as handle:
            pickle.dump(self, handle)


class ModelReader(pickle.Unpickler):
    """Also opens the models that were saved before this file had its present name."""

    def find_class(self, module, name):
        return Model if module.endswith(".benchmark.models") else super().find_class(module, name)


def load_model(path):
    with open(path, "rb") as handle:
        return ModelReader(handle).load()


def sample_steps(con, hours, stays, per_stay, seed, most_rows=None, target="sampled"):
    con.execute(f"CREATE OR REPLACE TEMP TABLE h AS SELECT stay, step, y FROM {hours} WHERE stay IN ({stays})")
    positive, stays_with_others = con.execute(
        "SELECT count(*) FILTER (WHERE y), count(DISTINCT stay) FILTER (WHERE NOT y) FROM h"
    ).fetchone()
    each = int(per_stay)
    if most_rows and stays_with_others:
        each = max(1, min(each, (int(most_rows) - positive) // stays_with_others))
    con.execute(f"""
        CREATE OR REPLACE TABLE {target} AS
        WITH n AS (
            SELECT stay, step,
                row_number() OVER (PARTITION BY stay ORDER BY md5(stay || ':' || step || ':' || {int(seed)})) AS k,
                count(*) OVER (PARTITION BY stay) AS m
            FROM h
            WHERE NOT y
        )
        SELECT stay, step, TRUE AS y, 1.0 AS weight
        FROM h
        WHERE y
        UNION ALL
        SELECT stay, step, FALSE, m / least(m, {each})
        FROM n
        WHERE k <= {each}
    """)
    rows, pos = con.execute(f"SELECT count(*), count(*) FILTER (WHERE y) FROM {target}").fetchone()
    return rows, pos, each

"""Save and load models trained with `python -m lab train`.

A model is two files with the same name:

    models/NAME.joblib   the fitted scikit-learn estimator (a pickle)
    models/NAME.json     its info file: features, config, the training and
                         test windows, held-out metrics, the scikit-learn
                         version and the SHA-256 of the .joblib file

Loading reads and checks the .json file first, refuses a .joblib whose
hash does not match it, and only then unpickles. Pickles can run code when
loaded, so only load model files you trained yourself.

joblib and scikit-learn are imported only when a model is loaded or saved.
"""

import hashlib
import json
import platform
import warnings
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from . import features

FORMAT = "kxbtc-lab-model/1"
REMINDER = ("note: loading {path}. Model files are pickles that can run code; "
            "only load model files you trained yourself.")


class ModelError(Exception):
    """A model or info file that is missing, damaged or does not match."""


@dataclass
class Model:
    """A loaded model and its info file."""

    path: Path
    info: dict
    estimator: object

    @property
    def features(self):
        return self.info["features"]

    def probabilities(self, snaps):
        """The model's chance that our side wins, for each snapshot.

        None for a snapshot where one of the model's features is missing.
        """
        rows = [features.compute(self.features, snap) for snap in snaps]
        complete = [row for row in rows if row is not None]
        if not complete:
            return [None] * len(rows)
        probs = iter(self.estimator.predict_proba(complete)[:, 1])
        return [None if row is None else float(next(probs)) for row in rows]

    def probability(self, snap):
        return self.probabilities([snap])[0]


def info_path(path):
    """The .json info file that goes with a .joblib model file."""
    return Path(path).with_suffix(".json")


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_info(path):
    """Read and check a model's info file without loading the model."""
    sidecar = info_path(path)
    try:
        info = json.loads(sidecar.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ModelError(f"no info file {sidecar}; models come with the .json file "
                         f"that python -m lab train writes") from None
    except (OSError, ValueError) as exc:
        raise ModelError(f"cannot read {sidecar}: {exc}") from None
    if not isinstance(info, dict) or info.get("format") != FORMAT:
        raise ModelError(f"{sidecar} is not a model info file ({FORMAT})")
    names = info.get("features")
    if not isinstance(names, list) or not names:
        raise ModelError(f"{sidecar} lists no features")
    try:
        features.check_names(names)
    except features.FeatureError as exc:
        raise ModelError(f"{sidecar}: {exc}") from None
    for part in ("train", "test"):
        window = info.get(part)
        if not isinstance(window, dict) or not {"first_close_ts", "last_close_ts"} <= set(window):
            raise ModelError(f"{sidecar} has no {part} window")
    return info


def save(estimator, info, path):
    """Write the estimator to `path` and its info file next to it."""
    import joblib
    import sklearn

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(estimator, path)
    info = {
        "format": FORMAT,
        **info,
        "model_file": path.name,
        "sha256": file_hash(path),
        "sklearn_version": sklearn.__version__,
        "python_version": platform.python_version(),
        "created": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    info_path(path).write_text(json.dumps(info, indent=1) + "\n", encoding="utf-8")
    return info


def load(path, log=print):
    """Load a model after checking its info file and hash."""
    path = Path(path)
    if not path.is_file():
        raise ModelError(f"model file not found: {path}")
    info = read_info(path)
    if file_hash(path) != info.get("sha256"):
        raise ModelError(f"{path} does not match the sha256 in {info_path(path).name}; "
                         f"retrain it or restore the matching files")
    log(REMINDER.format(path=path))
    import joblib
    import sklearn
    from sklearn.exceptions import InconsistentVersionWarning

    trained_with = info.get("sklearn_version")
    with warnings.catch_warnings():
        if trained_with != sklearn.__version__:
            log(f"note: {path.name} was trained with scikit-learn {trained_with}, "
                f"this is {sklearn.__version__}; retrain it if predictions look wrong")
            # The note above says it once; scikit-learn would warn per object.
            warnings.simplefilter("ignore", InconsistentVersionWarning)
        try:
            estimator = joblib.load(path)
        except Exception as exc:
            hint = ("retrain it" if trained_with == sklearn.__version__ else
                    f"it was trained with scikit-learn {trained_with}, this is "
                    f"{sklearn.__version__}; retrain it or install that version")
            raise ModelError(f"cannot load {path} ({type(exc).__name__}: {exc}); "
                             f"{hint}") from None
    if not hasattr(estimator, "predict_proba"):
        raise ModelError(f"{path} does not hold a classifier")
    return Model(path=path, info=info, estimator=estimator)


_cache = {}


def load_cached(path, log=print):
    """load(), reusing the loaded model until the file changes."""
    path = Path(path).resolve()
    try:
        stat = path.stat()
    except OSError:
        raise ModelError(f"model file not found: {path}") from None
    key = (stat.st_mtime_ns, stat.st_size)
    cached = _cache.get(path)
    if cached is None or cached[0] != key:
        _cache[path] = (key, load(path, log))
    return _cache[path][1]


def not_after_training(info, close_times):
    """(before, inside): the close times in `close_times` that fall before
    the model's training window, and inside it (first to last training
    contract close). Only later contracts are a fair test of the model."""
    first, last = info["train"]["first_close_ts"], info["train"]["last_close_ts"]
    before = [ts for ts in close_times if ts < first]
    inside = [ts for ts in close_times if first <= ts <= last]
    return before, inside

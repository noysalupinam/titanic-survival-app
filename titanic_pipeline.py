"""
titanic_pipeline.py  (Imp v.2)

Shared preprocessing module for the Titanic project. The notebooks, the
seed study and the Streamlit app all import from here, so the model is
always built and loaded with exactly the same code.

Changes compared with Kai's v1 notebooks
  Fix 1   Ticket group sizes are counted over ALL passengers (train + test).
          This uses no survival labels, so it is not leakage. v1 counted
          tickets inside each training fold only, so 114 of 418 test
          passengers looked like they travelled alone.
  Fix 5   Missing ages are filled with the median of the same Title and
          Pclass, learned inside each training fold. v1's own experiment
          showed the Title median beats linear regression (MAE 9.55 vs 9.98),
          and the regression had no Title, so boys ("Master") got adult ages.
  Fix 9   OneHotEncoder(sparse_output=False) instead of sparse=False, which
          was removed in scikit-learn 1.4.
  Fix 10  The custom classes live in this importable module, so a pipeline
          saved with joblib can be loaded by any other script or Streamlit.
"""

import json
import platform

import numpy as np
import pandas as pd
import sklearn
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.ensemble import VotingClassifier
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TITLE_MAP = {"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"}
MAIN_TITLES = ["Mr", "Mrs", "Miss", "Master"]

# Raw columns a single passenger needs (used by Streamlit)
RAW_INPUT_COLUMNS = ["Pclass", "Name", "Sex", "Age", "SibSp", "Parch",
                     "Ticket", "Fare", "Cabin", "Embarked"]


# ------------------------------------------------------------------ helpers
def load_data(data_dir="data"):
    train = pd.read_csv(f"{data_dir}/train.csv")
    test = pd.read_csv(f"{data_dir}/test.csv")
    X = train.drop(columns=["Survived"])
    y = train["Survived"].copy()
    return X, y, test


def extract_title(names):
    title = names.str.extract(r",\s*([^.]*)\.", expand=False).str.strip()
    title = title.replace(TITLE_MAP)
    return title.where(title.isin(MAIN_TITLES), "Rare")


def compute_ticket_counts(*frames):
    """Fix 1: how many passengers share each ticket, over train + test."""
    tickets = pd.concat([f["Ticket"] for f in frames], ignore_index=True)
    return tickets.value_counts()


# ------------------------------------------------------------------ imputer
class TitanicImputer(BaseEstimator, TransformerMixin):
    """Fills Age, Fare and Embarked. All statistics are learned in fit(),
    so inside cross-validation they come from the training fold only."""

    def fit(self, X, y=None):
        titles = extract_title(X["Name"])
        known = X["Age"].notna()
        # Fix 5: Title + Pclass median, with Title and global fallbacks
        self.age_title_class_ = (X.loc[known].assign(Title=titles[known])
                                 .groupby(["Title", "Pclass"])["Age"].median())
        self.age_title_ = (X.loc[known].assign(Title=titles[known])
                           .groupby("Title")["Age"].median())
        self.age_global_ = X["Age"].median()
        self.fare_medians_ = X.groupby("Pclass")["Fare"].median()
        self.fare_global_ = X["Fare"].median()
        self.embarked_mode_ = X["Embarked"].mode()[0]
        return self

    def _age_for(self, title, pclass):
        if (title, pclass) in self.age_title_class_.index:
            return self.age_title_class_[(title, pclass)]
        if title in self.age_title_.index:
            return self.age_title_[title]
        return self.age_global_

    def transform(self, X):
        X = X.copy()
        X["AgeMissing"] = X["Age"].isna().astype(int)
        missing = X["Age"].isna()
        if missing.any():
            titles = extract_title(X.loc[missing, "Name"])
            X.loc[missing, "Age"] = [self._age_for(t, p) for t, p in
                                     zip(titles, X.loc[missing, "Pclass"])]
        X["Fare"] = X["Fare"].fillna(X["Pclass"].map(self.fare_medians_))
        X["Fare"] = X["Fare"].fillna(self.fare_global_)
        X["Embarked"] = X["Embarked"].fillna(self.embarked_mode_)
        return X


# ------------------------------------------------------- feature engineering
class TitanicFeatureEngineer(BaseEstimator, TransformerMixin):
    """Same features as v1. ticket_counts is passed in from
    compute_ticket_counts(train, test) (Fix 1)."""

    def __init__(self, ticket_counts=None, min_prefix_count=10):
        self.ticket_counts = ticket_counts
        self.min_prefix_count = min_prefix_count

    @staticmethod
    def extract_ticket_prefix(tickets):
        return (tickets.str.upper()
                .str.replace(r"\d+", "", regex=True)
                .str.replace(r"[^A-Z]", "", regex=True)
                .replace("", "None"))

    def fit(self, X, y=None):
        if self.ticket_counts is None:      # fallback: v1 behaviour
            self.ticket_counts_ = X["Ticket"].value_counts()
        else:
            self.ticket_counts_ = self.ticket_counts
        prefix_counts = self.extract_ticket_prefix(X["Ticket"]).value_counts()
        self.common_prefixes_ = list(
            prefix_counts[prefix_counts >= self.min_prefix_count].index)
        return self

    def transform(self, X):
        X = X.copy()
        # Family
        X["FamilySize"] = X["SibSp"] + X["Parch"] + 1
        X["IsAlone"] = (X["FamilySize"] == 1).astype(int)
        X["FamilySizeCategory"] = pd.cut(
            X["FamilySize"], bins=[0, 1, 4, np.inf],
            labels=["Alone", "Small", "Large"]).astype(str)
        # Name
        X["Title"] = extract_title(X["Name"])
        # Cabin
        X["HasCabin"] = X["Cabin"].notna().astype(int)
        # .map instead of .str so a column with only missing cabins also works
        X["Deck"] = X["Cabin"].map(
            lambda c: c[0] if isinstance(c, str) and c else "Unknown").replace({"T": "Unknown"})
        # Ticket
        X["Ticket"] = X["Ticket"].astype(str)
        X["TicketGroupSize"] = X["Ticket"].map(self.ticket_counts_).fillna(1)
        prefix = self.extract_ticket_prefix(X["Ticket"])
        X["TicketPrefix"] = prefix.where(prefix.isin(self.common_prefixes_), "Rare")
        # Fare
        X["LogFare"] = np.log1p(X["Fare"])
        X["FarePerPerson"] = X["Fare"] / X["TicketGroupSize"]
        # Age
        X["AgeGroup"] = pd.cut(
            X["Age"], bins=[0, 12, 18, 35, 60, np.inf],
            labels=["Child", "Teenager", "YoungAdult", "Adult", "Senior"],
            right=False).astype(str)
        X["IsChild"] = (X["Age"] < 12).astype(int)
        # Interactions
        X["SexClass"] = X["Sex"] + "_" + X["Pclass"].astype(str)
        X["SexAge"] = X["Sex"] + "_" + X["AgeGroup"]
        return X


# ---------------------------------------------------------- feature catalog
NUMERICAL = ["Pclass", "Age", "SibSp", "Parch", "Fare", "FamilySize",
             "TicketGroupSize", "LogFare", "FarePerPerson"]
BINARY = ["AgeMissing", "IsAlone", "HasCabin", "IsChild"]
CATEGORICAL = ["Sex", "Embarked", "FamilySizeCategory", "Title", "Deck",
               "TicketPrefix", "AgeGroup", "SexClass", "SexAge"]
CANDIDATE_FEATURES = NUMERICAL + BINARY + CATEGORICAL

ORIGINAL = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]
FEATURE_GROUPS = {
    "Family": ["FamilySize", "IsAlone", "FamilySizeCategory"],
    "Name": ["Title"],
    "Cabin": ["HasCabin", "Deck"],
    "Ticket": ["TicketGroupSize", "TicketPrefix"],
    "Fare": ["LogFare", "FarePerPerson"],
    "Age": ["AgeMissing", "AgeGroup", "IsChild"],
    "Interaction": ["SexClass", "SexAge"],
}


def create_preprocessor(features=None, scale=True):
    features = features or CANDIDATE_FEATURES
    num = [c for c in NUMERICAL if c in features]
    binary = [c for c in BINARY if c in features]
    cat = [c for c in CATEGORICAL if c in features]
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler() if scale else "passthrough", num),
            ("bin", "passthrough", binary),
            # Fix 9
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),
        ],
        remainder="drop",
    )


def create_model_pipeline(model, ticket_counts, features=None, scale=True):
    return Pipeline([
        ("imputer", TitanicImputer()),
        ("feature_engineer", TitanicFeatureEngineer(ticket_counts=ticket_counts)),
        ("preprocessor", create_preprocessor(features, scale)),
        ("classifier", model),
    ])


def create_pca_pipeline(model, ticket_counts, n_components):
    return Pipeline([
        ("imputer", TitanicImputer()),
        ("feature_engineer", TitanicFeatureEngineer(ticket_counts=ticket_counts)),
        ("preprocessor", create_preprocessor(CANDIDATE_FEATURES, scale=False)),
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=n_components, svd_solver="full")),
        ("classifier", model),
    ])


# --------------------------------------------------- group survival features
GROUP_FEATURES = ["GroupKnown", "GroupSurvRate", "WCKnown", "WCSurvRate",
                  "WCAllDied", "WCAllLived"]


class GroupSurvivalFeatures(BaseEstimator, TransformerMixin):
    """What happened to the passenger's travel group, without leakage.

    A group is everyone sharing the same Ticket, or the same Surname with the
    same Fare (families on separate tickets). fit(X, y) stores the outcomes of
    the passengers it is given, which inside CV is the training fold only.
    transform() then describes, for each passenger, the OTHER known members:
    the passenger's own label is never used (leave-one-out by PassengerId),
    and validation / test passengers only see training-fold outcomes.

    Features
      GroupKnown     number of other group members with a known outcome
      GroupSurvRate  their survival rate (training-fold mean if none known)
      WCKnown        known members who are women or boys (title Master)
      WCSurvRate     survival rate of those women and boys
      WCAllDied      1 if at least one is known and all of them died
      WCAllLived     1 if at least one is known and all of them survived
    """

    @staticmethod
    def _keys(X):
        surname = X["Name"].str.split(",").str[0].str.strip()
        family = surname + "_" + X["Fare"].round(2).astype(str)
        return ("T_" + X["Ticket"].astype(str)).values, ("F_" + family).values

    @staticmethod
    def _woman_or_child(X):
        return ((X["Sex"] == "female") | (extract_title(X["Name"]) == "Master")).values

    def fit(self, X, y):
        y = np.asarray(y).astype(int)
        tickets, families = self._keys(X)
        wc = self._woman_or_child(X)
        self.members_ = {}
        for pid, tk, fk, lab, w in zip(X["PassengerId"].values, tickets, families, y, wc):
            for key in (tk, fk):
                self.members_.setdefault(key, {})[pid] = (lab, w)
        # Fallback when no other group member is known: ONE constant per fold
        # for everyone. (A per-passenger leave-one-out mean would differ by a
        # tiny amount between survivors and non-survivors, and tree models can
        # read the label from that difference: classic target-encoding leak.)
        self.prior_ = float(y.mean())
        self.prior_wc_ = float(y[wc].mean()) if wc.any() else self.prior_
        return self

    def transform(self, X):
        X = X.copy()
        tickets, families = self._keys(X)
        out = np.zeros((len(X), len(GROUP_FEATURES)))
        for i, (pid, tk, fk) in enumerate(zip(X["PassengerId"].values, tickets, families)):
            others = {}
            for key in (tk, fk):
                others.update(self.members_.get(key, {}))
            others.pop(pid, None)                       # never use own label
            labels = np.array([v[0] for v in others.values()], dtype=float)
            wc_lab = np.array([v[0] for v in others.values() if v[1]], dtype=float)
            n, n_wc = len(labels), len(wc_lab)
            out[i] = [n,
                      labels.mean() if n else self.prior_,
                      n_wc,
                      wc_lab.mean() if n_wc else self.prior_wc_,
                      float(n_wc > 0 and wc_lab.max() == 0),
                      float(n_wc > 0 and wc_lab.min() == 1)]
        for j, col in enumerate(GROUP_FEATURES):
            X[col] = out[:, j]
        return X


def add_group_features(estimator):
    """Returns an unfitted copy of a pipeline (or a voting / stacking ensemble
    of pipelines) with GroupSurvivalFeatures inserted after feature
    engineering and the six group columns added to the model inputs."""
    from sklearn.base import clone
    est = clone(estimator)

    def patch(p):
        if not isinstance(p, Pipeline) or "group" in p.named_steps:
            return
        names = [n for n, _ in p.steps]
        p.steps.insert(names.index("feature_engineer") + 1,
                       ("group", GroupSurvivalFeatures()))
        pre = p.named_steps["preprocessor"]
        pre.set_params(transformers=[
            (n, t, list(cols) + GROUP_FEATURES if n == "num" else cols)
            for n, t, cols in pre.transformers])

    patch(est)
    for _, member in getattr(est, "estimators", []) or []:
        patch(member)
    return est


class WCGRuleClassifier(ClassifierMixin, BaseEstimator):
    """Simple, explainable baseline (the woman-child-group rule):
    start from the gender rule, then
      a boy survives if all known women and boys in his group survived,
      a woman dies if all known women and boys in her group died.
    Expects the output of TitanicFeatureEngineer + GroupSurvivalFeatures."""

    def fit(self, X, y=None):
        self.classes_ = np.array([0, 1])
        return self

    def predict(self, X):
        pred = np.array((X["Sex"] == "female").astype(int).values, copy=True)
        boy = (X["Title"] == "Master").values
        pred[boy & (X["WCAllLived"].values == 1)] = 1
        pred[(X["Sex"] == "female").values & (X["WCAllDied"].values == 1)] = 0
        return pred

    def predict_proba(self, X):
        p = self.predict(X).astype(float)
        return np.column_stack([1 - p, p])


def create_wcg_rule_pipeline(ticket_counts):
    return Pipeline([
        ("imputer", TitanicImputer()),
        ("feature_engineer", TitanicFeatureEngineer(ticket_counts=ticket_counts)),
        ("group", GroupSurvivalFeatures()),
        ("classifier", WCGRuleClassifier()),
    ])


# ------------------------------------------------------- custom classifiers
# Defined here (not in a script) so that saved models can be loaded anywhere.
class GenderClassifier(ClassifierMixin, BaseEstimator):
    """Baseline: every woman survives, every man dies."""

    def fit(self, X, y=None):
        self.classes_ = np.array([0, 1])
        return self

    def predict(self, X):
        return (X["Sex"] == "female").astype(int).values

    def predict_proba(self, X):
        p = self.predict(X).astype(float)
        return np.column_stack([1 - p, p])


class HardVotingClassifier(VotingClassifier):
    """Hard voting with a score for ROC-AUC (share of members voting 1)."""

    def decision_function(self, X):
        votes = np.column_stack([e.predict(X) for e in self.estimators_])
        return votes.mean(axis=1)



# ------------------------------------------------------------ save and load
def save_model(pipeline, path_prefix, extra_info=None):
    """Fix 10: saves <prefix>.joblib (the fitted pipeline, including its
    column handling) and <prefix>_card.json (inputs, outputs, versions)."""
    import joblib
    joblib.dump(pipeline, f"{path_prefix}.joblib")
    card = {
        "raw_input_columns": RAW_INPUT_COLUMNS,
        "encoded_feature_names": _encoded_names(pipeline),
        "python_version": platform.python_version(),
        "sklearn_version": sklearn.__version__,
    }
    card.update(extra_info or {})
    with open(f"{path_prefix}_card.json", "w") as f:
        json.dump(card, f, indent=2, default=str)
    return card


def _encoded_names(pipeline):
    def names_from(pipe):
        if hasattr(pipe, "named_steps") and "preprocessor" in pipe.named_steps:
            return list(pipe.named_steps["preprocessor"].get_feature_names_out())
        return None
    direct = names_from(pipeline)
    if direct is not None:
        return direct
    # Ensembles: one feature list per member pipeline
    members = getattr(pipeline, "named_estimators_", {})
    return {name: names_from(est) for name, est in members.items()}


def load_model(path_prefix):
    import joblib
    pipeline = joblib.load(f"{path_prefix}.joblib")
    with open(f"{path_prefix}_card.json") as f:
        card = json.load(f)
    return pipeline, card

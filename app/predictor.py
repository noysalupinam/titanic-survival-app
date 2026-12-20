"""
predictor.py  (Imp v.2 app, Phase A)

Everything the app needs that is not user interface:
  build_group()   turns the form answers into rows in Kaggle's raw format
  Predictor       loads the 3 saved group models and predicts a group

The app never builds model features itself: it creates the same raw columns
as train.csv and the saved pipelines do the rest (same code as training).
"""

import os
import sys

import numpy as np
import pandas as pd

APP_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(APP_DIR)
sys.path.insert(0, ROOT)
import titanic_pipeline as tp  # noqa: E402

MODEL_DIR = os.path.join(ROOT, "results", "final_models", "group")
MODELS = {"CatBoost": "catboost", "Soft Voting": "soft_voting", "SVM (RBF)": "svm_rbf"}
PORTS = {"Southampton": "S", "Cherbourg": "C", "Queenstown": "Q"}
RELATIONS = ["Spouse", "Sibling", "Parent", "Child"]
MAX_GROUP = 11                    # largest real ticket group on the Titanic
# Median fare PER PERSON by class in the real data (train + test), in 1912 pounds
MEDIAN_FARE_PP = {1: 29.7, 2: 12.4, 3: 7.8}
NEW_TICKET_BASE = 990000          # numeric tickets, like most real ones


# --------------------------------------------------------------- inputs
def title_for(sex, age, married):
    if sex == "male":
        return "Master" if (age is not None and age < 15) else "Mr"
    return "Mrs" if married else "Miss"


def family_counts(lead_index, people):
    """SibSp and Parch for every person, from relations to the lead passenger.
    people: list of dicts with 'relation' (None for the lead)."""
    rel = [p["relation"] for p in people]
    n = {r: rel.count(r) for r in RELATIONS}
    out = []
    for p in people:
        r = p["relation"]
        if r is None:                                   # lead passenger
            sibsp = n["Spouse"] + n["Sibling"]
            parch = n["Parent"] + n["Child"]
        elif r == "Spouse":
            sibsp, parch = 1, n["Child"]
        elif r == "Sibling":
            sibsp, parch = 1 + n["Sibling"] - 1, n["Parent"]
        elif r == "Parent":
            sibsp, parch = n["Parent"] - 1, 1 + n["Sibling"]
        else:                                           # Child
            sibsp, parch = n["Child"] - 1, 1 + n["Spouse"]
        out.append((sibsp, parch))
    return out


def build_group(people, pclass, port, fare_per_person, has_cabin, deck, ticket):
    """people: list of dicts (first, surname, sex, age or None, married, relation).
    Returns a DataFrame with Kaggle's raw columns, one row per traveller."""
    counts = family_counts(0, people)
    group_size = len(people)
    rows = []
    for i, (p, (sibsp, parch)) in enumerate(zip(people, counts)):
        title = title_for(p["sex"], p["age"], p.get("married", False))
        rows.append({
            "PassengerId": 100000 + i,
            "Pclass": pclass,
            "Name": f"{p['surname'].strip() or 'Traveller'}, {title}. {p['first'].strip() or (f'Companion {i}' if i else 'Traveller')}",
            "Sex": p["sex"],
            "Age": np.nan if p["age"] is None else float(p["age"]),
            "SibSp": sibsp,
            "Parch": parch,
            "Ticket": str(ticket),
            # Kaggle's Fare is the total paid for the whole ticket
            "Fare": float(fare_per_person) * group_size,
            "Cabin": f"{deck}{40 + i}" if has_cabin else np.nan,
            "Embarked": PORTS[port],
            "Title": title,
            "Relation": p["relation"] or "Lead passenger",
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------- ticket office
class TicketOffice:
    """Draws ticket offers from REAL 1912 tickets (train + test).

    Every offer is one real ticket of the chosen class, so price per person,
    port and cabin come together exactly as they did in 1912: 1st class
    tickets usually include a recorded cabin on decks A to E, 3rd class
    tickets almost never have one, and Queenstown was mostly 3rd class.
    """

    def __init__(self, data_dir=os.path.join(ROOT, "data")):
        X, _, T = tp.load_data(data_dir)
        allp = pd.concat([X, T], ignore_index=True)
        tickets = (allp.groupby("Ticket")
                   .agg(Pclass=("Pclass", "first"), Fare=("Fare", "first"),
                        Embarked=("Embarked", "first"), Cabin=("Cabin", "first"),
                        Size=("Ticket", "size"))
                   .reset_index())
        tickets = tickets[tickets["Fare"].notna() & (tickets["Fare"] > 0)
                          & tickets["Embarked"].notna()].copy()
        tickets["FarePP"] = (tickets["Fare"] / tickets["Size"]).round(2)
        tickets["Deck"] = tickets["Cabin"].map(
            lambda c: c[0] if isinstance(c, str) and c[0] != "T" else None)
        self.tickets = tickets
        inv_ports = {v: k for k, v in PORTS.items()}
        self.port_name = inv_ports
        self.stats = (tickets.groupby("Pclass")
                      .agg(n=("Ticket", "size"),
                           fare_min=("FarePP", lambda s: s.quantile(0.05)),
                           fare_med=("FarePP", "median"),
                           fare_max=("FarePP", lambda s: s.quantile(0.95)),
                           cabin_rate=("Deck", lambda d: d.notna().mean())))

    def offers(self, pclass, n=3, seed=None):
        pool = self.tickets[self.tickets["Pclass"] == pclass]
        rows = pool.sample(n=n, random_state=seed, replace=False)
        out = []
        for label, (_, r) in zip("ABCDEFG", rows.iterrows()):
            out.append({"label": f"Offer {label}",
                        "fare_pp": float(r["FarePP"]),
                        "port": self.port_name[r["Embarked"]],
                        "has_cabin": bool(pd.notna(r["Deck"])),
                        "deck": r["Deck"] if pd.notna(r["Deck"]) else None})
        return out


# --------------------------------------------------------------- models
def _set_ticket_counts(est, counts):
    """Ticket counts live inside every fitted feature engineer, including the
    members of an ensemble. A new ticket must be added there, otherwise a
    group of 4 would be treated as 4 people travelling alone."""
    if hasattr(est, "named_steps") and "feature_engineer" in est.named_steps:
        est.named_steps["feature_engineer"].ticket_counts_ = counts
    for member in getattr(est, "estimators_", []) or []:
        _set_ticket_counts(member, counts)
    final = getattr(est, "final_estimator_", None)
    if final is not None:
        _set_ticket_counts(final, counts)


def _get_ticket_counts(est):
    if hasattr(est, "named_steps") and "feature_engineer" in est.named_steps:
        return est.named_steps["feature_engineer"].ticket_counts_
    for member in getattr(est, "estimators_", []) or []:
        found = _get_ticket_counts(member)
        if found is not None:
            return found
    return None


class Predictor:
    def __init__(self, model_dir=MODEL_DIR):
        self.models, self.cards = {}, {}
        for name, short in MODELS.items():
            model, card = tp.load_model(os.path.join(model_dir, short))
            self.models[name], self.cards[name] = model, card
        self.base_counts = _get_ticket_counts(next(iter(self.models.values()))).copy()

    def predict(self, group_df):
        raw = group_df[tp.RAW_INPUT_COLUMNS + ["PassengerId"]].copy()
        counts = self.base_counts.copy()
        for ticket, n in raw["Ticket"].value_counts().items():
            counts[ticket] = counts.get(ticket, 0) + n if ticket in counts else n
        out = group_df[["Name", "Title", "Sex", "Age", "Relation"]].copy()
        for name, model in self.models.items():
            _set_ticket_counts(model, counts)
            out[name] = model.predict_proba(raw)[:, 1]
            _set_ticket_counts(model, self.base_counts)
        probs = out[list(MODELS)]
        out["Spread"] = probs.max(axis=1) - probs.min(axis=1)
        out["Models agree"] = ((probs >= 0.5).all(axis=1) | (probs < 0.5).all(axis=1))
        return out

    def predict_alone(self, people, pclass, port, fare_per_person, has_cabin, deck,
                      ticket_base):
        """Each traveller on their own ticket, no family aboard, same class,
        port, price per person and deck. Returns one row per traveller."""
        rows = []
        for i, p in enumerate(people):
            solo = dict(p, relation=None)
            g = build_group([solo], pclass, port, fare_per_person, has_cabin, deck,
                            ticket_base + 1 + i)
            rows.append(self.predict(g).iloc[0][list(MODELS)])
        return pd.DataFrame(rows).reset_index(drop=True)

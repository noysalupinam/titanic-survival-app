"""
lab.py  (Imp v.2 app, Phase D)

Logic for the what-if lab and the games, kept apart from the user interface:
  age_check()        unusual-value check against real passengers (percentiles)
  facts_for()        what actually happened in 1912 to passengers like this one
  scenario_prob()    survival chance of one traveller under a changed scenario
  best_possible()    "Is it possible?": searches every class / port / cabin /
                     with-or-without-group combination
  guess_points(), iceberg_points()   game scores
"""

import itertools

import numpy as np
import pandas as pd

import predictor as P

tp = P.tp
TYPICAL_DECK = {1: "C", 2: "F", 3: "F"}      # most common recorded deck per class
ORD = {1: "1st", 2: "2nd", 3: "3rd"}


class Facts:
    """Real 1912 numbers used for checks and explanations."""

    def __init__(self):
        X, y, T = tp.load_data(P.os.path.join(P.ROOT, "data"))
        allp = pd.concat([X, T], ignore_index=True)
        allp["Title"] = tp.extract_title(allp["Name"])
        self.age_range = (allp.dropna(subset=["Age"])
                          .groupby(["Title", "Pclass"])["Age"]
                          .quantile([0.01, 0.99]).unstack())
        tr = X.copy()
        tr["Survived"] = y.values
        tr["Child"] = tr["Age"] < 15
        self.by_sex_class = tr.groupby(["Sex", "Pclass"])["Survived"].agg(["mean", "size"])
        self.child_by_class = tr[tr["Child"]].groupby("Pclass")["Survived"].agg(["mean", "size"])

    def age_check(self, title, pclass, age):
        """Returns a warning text if fewer than 1% of real passengers with this
        title and class were this young or this old, otherwise None.
        Percentiles are used instead of a normal distribution because ages
        (and fares) on the Titanic are skewed."""
        if age is None or (title, pclass) not in self.age_range.index:
            return None
        lo, hi = self.age_range.loc[(title, pclass)]
        if age < lo or age > hi:
            return (f"Age {age} is unusual for a '{title}' in {ORD[pclass]} class "
                    f"(98% of real ones were {lo:.0f} to {hi:.0f}). "
                    "Few passengers like this, so treat the result with care.")
        return None

    def facts_for(self, sex, age, pclass):
        lines = []
        if age is not None and age < 15:
            m, n = self.child_by_class.loc[pclass]
            lines.append(f"Children under 15 in {ORD[pclass]} class: {m:.0%} survived ({int(n)} in our data).")
        m, n = self.by_sex_class.loc[(sex, pclass)]
        who = "Women" if sex == "female" else "Men"
        lines.append(f"{who} in {ORD[pclass]} class: {m:.0%} survived ({int(n)} in our data).")
        return lines


def reasons(row, together_p, alone_p, pclass, has_cabin):
    """Short, plain-language reasons for one traveller's result."""
    out = []
    child = not pd.isna(row["Age"]) and row["Age"] < 15
    if row["Sex"] == "female":
        out.append("👩 Women were put in the lifeboats first.")
    elif child:
        out.append("🧒 Children were put in the lifeboats first.")
    else:
        out.append("🧔 Adult men were mostly left behind: 'women and children first'.")
    out.append({1: "🎩 1st class cabins were closest to the lifeboats.",
                2: "🎫 2nd class: in between, mostly better than 3rd.",
                3: "⚓ 3rd class was deep in the ship, far from the lifeboats."}[pclass])
    if has_cabin and pclass > 1:
        out.append("🛏️ A recorded cabin is a sign of a better-documented, often better-placed passenger.")
    if alone_p is not None:
        d = (together_p - alone_p) * 100
        if d >= 2:
            out.append(f"👨‍👩‍👧 Your group adds {d:.0f} pts compared with travelling alone.")
        elif d <= -2:
            out.append(f"👨‍👩‍👧 Your group costs {-d:.0f} pts compared with travelling alone.")
    return out


# ------------------------------------------------------------- scenarios
def scenario_people(people, idx, age):
    """Same group, with the chosen traveller's age replaced."""
    changed = [dict(p) for p in people]
    changed[idx]["age"] = age
    return changed


def scenario_prob(predictor, people, idx, s, model, ticket):
    """s: dict with pclass, port, fare_pp, has_cabin, deck, together, age."""
    ppl = scenario_people(people, idx, s["age"])
    deck = s["deck"] if s["has_cabin"] else None
    if s["together"] and len(ppl) > 1:
        g = P.build_group(ppl, s["pclass"], s["port"], s["fare_pp"], s["has_cabin"], deck, ticket)
        return float(predictor.predict(g).iloc[idx][model])
    solo = dict(ppl[idx], relation=None)
    g = P.build_group([solo], s["pclass"], s["port"], s["fare_pp"], s["has_cabin"], deck,
                      ticket + 7)
    return float(predictor.predict(g).iloc[0][model])


def fare_for(original, pclass, office):
    """Keep the bought price if the class is unchanged, else the class median."""
    if pclass == original["pclass"]:
        return original["fare_pp"]
    return float(office.stats.loc[pclass, "fare_med"])


def changes_between(original, s):
    keys = ["pclass", "port", "has_cabin", "together", "age"]
    return [k for k in keys if s[k] != original[k]]


def best_possible(predictor, office, people, idx, original, model, ticket):
    """Tries every class x port x cabin x (with / without group) combination
    for this traveller, with their own age. Returns all results, best first."""
    rows = []
    group_options = [True, False] if len(people) > 1 else [False]
    for pclass, port, cabin, together in itertools.product(
            [1, 2, 3], list(P.PORTS), [True, False], group_options):
        s = {"pclass": pclass, "port": port, "fare_pp": fare_for(original, pclass, office),
             "has_cabin": cabin, "deck": original["deck"] if (cabin and pclass == original["pclass"]
                                                              and original["deck"]) else TYPICAL_DECK[pclass],
             "together": together, "age": original["age"]}
        p = scenario_prob(predictor, people, idx, s, model, ticket)
        rows.append({**s, "probability": p, "changes": len(changes_between(original, s))})
    df = pd.DataFrame(rows).sort_values(["probability", "changes"], ascending=[False, True])
    return df.reset_index(drop=True)


# ---------------------------------------------------------------- scoring
def guess_points(guess_pct, actual_p):
    """100 points for a perfect guess, minus 1 per percentage point missed."""
    return int(max(0, 100 - abs(guess_pct - actual_p * 100)))


def iceberg_points(n_changes):
    """Beat the iceberg: 100 for one change, 20 points less per extra change."""
    return int(max(10, 120 - 20 * n_changes))


def badge(n_changes):
    return {1: "🥇 Lifeboat captain", 2: "🥈 First officer", 3: "🥉 Deckhand"}.get(
        n_changes, "🛟 Survivor")

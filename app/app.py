"""
Would you have survived the Titanic?   (Imp v.2 app)

Run from the "Imp v.2" folder:
    streamlit run app/app.py

Phase A: passengers and companions on one ticket, predictions from the 3 saved
         group models.
Phase B: ticket office with real 1912 ticket offers, boarding pass.
Phase C: 5-page wizard (Welcome, Passengers, Ticket office, Boarding pass,
         Results), stamps and gauges, model switch, alone vs together.
Phase F: bonus Model lab page (scores, group effect, reliability, honest
         evaluation, how it works) for the presentation and Q&A.
Phase D: guess-first game, reasons and 1912 facts, unusual-age checks, and a
         bonus what-if lab page with "Beat the iceberg", "Is it possible?"
         and a scoreboard shared by everyone using the app.
"""

import random

import altair as alt
import pandas as pd
import streamlit as st

import json
import os

import lab as L
import predictor as P

RESULTS = os.path.join(P.ROOT, "results")

st.set_page_config(page_title="Would you have survived the Titanic?",
                   page_icon="🚢", layout="wide")

PAGES = ["Welcome", "Passengers", "Ticket office", "Boarding pass", "Results"]
CLASS_NAME = {1: "1st class", 2: "2nd class", 3: "3rd class"}
NAVY, CREAM, GREEN, RED = "#1f2a44", "#fbf7ee", "#2e6b46", "#9e2a2b"
BRASS, TRACK = "#a67c2e", "#ddd2b6"
HEADING = "'Playfair Display', Georgia, serif"

SHIP_SVG = f"""
<svg viewBox="0 0 640 170" xmlns="http://www.w3.org/2000/svg" style="width:100%;max-width:620px">
  <g fill="none" stroke="{BRASS}" stroke-width="1.2" opacity="0.55">
    <path d="M0 150 Q20 142 40 150 T80 150 T120 150 T160 150 T200 150 T240 150 T280 150 T320 150 T360 150 T400 150 T440 150 T480 150 T520 150 T560 150 T600 150 T640 150"/>
    <path d="M0 162 Q20 154 40 162 T80 162 T120 162 T160 162 T200 162 T240 162 T280 162 T320 162 T360 162 T400 162 T440 162 T480 162 T520 162 T560 162 T600 162 T640 162"/>
  </g>
  <path d="M70 112 L570 112 L548 146 L96 146 Z" fill="{CREAM}"/>
  <path d="M84 128 L560 128 L548 146 L96 146 Z" fill="{RED}" opacity="0.85"/>
  <rect x="150" y="92" width="350" height="20" fill="{CREAM}"/>
  <rect x="190" y="78" width="260" height="14" fill="{CREAM}" opacity="0.9"/>
  <g fill="{CREAM}">{''.join(f'<circle cx="{x}" cy="120" r="2.2" fill="{NAVY}"/>' for x in range(110, 545, 14))}</g>
  {''.join(f'<rect x="{x}" y="34" width="22" height="46" fill="{BRASS}"/><rect x="{x}" y="34" width="22" height="9" fill="{NAVY}" opacity="0.9"/>' for x in (225, 278, 331, 384))}
  <line x1="120" y1="18" x2="120" y2="112" stroke="{CREAM}" stroke-width="2"/>
  <line x1="520" y1="18" x2="520" y2="112" stroke="{CREAM}" stroke-width="2"/>
  <line x1="120" y1="20" x2="520" y2="20" stroke="{CREAM}" stroke-width="0.8" opacity="0.6"/>
</svg>"""


# ------------------------------------------------------------------ setup
@st.cache_resource
def get_predictor():
    return P.Predictor()


@st.cache_resource
def get_office():
    return P.TicketOffice()


@st.cache_resource
def get_facts():
    return L.Facts()


@st.cache_resource
def get_scoreboard():
    """One list shared by every browser using this app (handy in a live demo)."""
    return []


def new_ticket():
    return P.NEW_TICKET_BASE + random.randint(1, 9000) * 10


def init_state():
    ss = st.session_state
    ss.setdefault("page", 1)
    ss.setdefault("store", {})           # every answer lives here, across pages
    ss.setdefault("comp_ids", [])        # companion ids (stable when one is removed)
    ss.setdefault("next_comp_id", 0)
    ss.setdefault("ticket", new_ticket())
    ss.setdefault("offers", None)
    ss.setdefault("offers_class", None)
    ss.setdefault("chosen", None)
    ss.setdefault("result", None)
    ss.setdefault("result_id", 0)
    ss.setdefault("lab_history", {})


def inject_css():
    st.markdown(f"""<style>
    [data-testid="stMetricValue"] {{ font-family: {HEADING}; color: {NAVY}; }}
    [data-testid="stVerticalBlockBorderWrapper"] {{ background: rgba(255,255,255,0.35); }}
    h1, h2, h3 {{ letter-spacing: 0.5px; }}
    .block-container {{ padding-top: 4.5rem; max-width: 1150px; }}
    header[data-testid="stHeader"] {{ background: transparent; }}
    </style>""", unsafe_allow_html=True)


def go(page):
    st.session_state.page = page


def reset():
    for k in list(st.session_state.keys()):
        del st.session_state[k]


# Widgets keep their value across pages: the value is stored in `store` and
# copied back into the widget before it is drawn (Streamlit forgets widgets
# that are not on the current page).
def _sync(key):
    st.session_state.store[key] = st.session_state["w_" + key]


def bound(widget, label, key, default, **kw):
    store = st.session_state.store
    store.setdefault(key, default)
    st.session_state["w_" + key] = store[key]
    return widget(label, key="w_" + key, on_change=_sync, args=(key,), **kw)


def val(key, default=None):
    return st.session_state.store.get(key, default)


# --------------------------------------------------------------- helpers
def people_from_store():
    alone = val("alone", True)
    comps = [] if alone else st.session_state.comp_ids
    relations = [val(f"c{c}_rel", "Child") for c in comps]
    lead_age = None if val("lead_unknown", False) else val("lead_age", 30)
    people = [{"first": val("first", ""), "surname": val("surname", ""),
               "sex": val("sex", "male"), "age": lead_age,
               "married": val("married", False) or "Spouse" in relations,
               "relation": None}]
    for c, rel in zip(comps, relations):
        sex = val(f"c{c}_sex", "female")
        people.append({"first": val(f"c{c}_first", ""), "surname": val("surname", ""),
                       "sex": sex,
                       "age": None if val(f"c{c}_unknown", False) else val(f"c{c}_age", 8),
                       "married": rel == "Spouse" and sex == "female",
                       "relation": rel})
    return people


def group_errors(people):
    errors = []
    rel = [p["relation"] for p in people[1:]]
    if not val("surname", "").strip():
        errors.append("Please enter a surname: your whole group travels under it.")
    if rel.count("Spouse") > 1:
        errors.append("Only one spouse can travel with you.")
    if rel.count("Parent") > 2:
        errors.append("At most two parents can travel with you.")
    return errors


def chosen_offer():
    i = st.session_state.chosen
    return None if i is None else st.session_state.offers[i]


def build_current_group():
    offer = chosen_offer()
    return P.build_group(people_from_store(), val("pclass", 3), offer["port"],
                         offer["fare_pp"], offer["has_cabin"], offer["deck"],
                         st.session_state.ticket)


def nav(back=None, next_label=None, next_page=None, next_ok=True, help_text=None):
    st.write("")
    left, _, right = st.columns([1, 3, 1.4])
    if back:
        left.button("← Back", on_click=go, args=(back,), width="stretch")
    if next_label:
        right.button(next_label, type="primary", disabled=not next_ok,
                     on_click=go, args=(next_page,), width="stretch", help=help_text)


def header():
    page = st.session_state.page
    if page > len(PAGES):
        st.progress(1.0, text="Bonus · " + {6: "What-if lab", 7: "Model lab"}[page])
        return
    st.progress(page / len(PAGES), text=f"Step {page} of {len(PAGES)} · {PAGES[page - 1]}")


# ------------------------------------------------------------- page 1
def page_welcome():
    st.markdown(f"""
<div style="background:{NAVY};color:{CREAM};border-radius:16px;padding:10px">
 <div style="border:2px solid {BRASS};border-radius:12px;padding:6px">
  <div style="border:1px solid {BRASS};border-radius:9px;padding:34px 28px 26px;text-align:center">
    <div style="letter-spacing:7px;font-size:0.85em;color:{BRASS}">
      SOUTHAMPTON · CHERBOURG · QUEENSTOWN → NEW YORK</div>
    <div style="font-family:{HEADING};font-size:1.1em;letter-spacing:4px;margin-top:6px">
      MAIDEN VOYAGE · 10 APRIL 1912</div>
    <div style="margin:14px auto 2px">{SHIP_SVG}</div>
    <div style="font-family:{HEADING};font-weight:800;font-size:3.1em;line-height:1.1;margin:10px 0 12px">
      Would you have survived<br>the Titanic?</div>
    <div style="width:140px;height:2px;background:{BRASS};margin:0 auto 14px"></div>
    <div style="font-size:1.1em;opacity:0.92;max-width:700px;margin:0 auto;font-style:italic">
      Board with your family, buy a real 1912 ticket and find out what our machine learning
      models, trained on the real passenger list, think of your chances.</div>
  </div>
 </div>
</div>""", unsafe_allow_html=True)
    st.write("")
    a, b, c = st.columns(3)
    a.metric("People aboard", "2,224")
    b.metric("Lost at sea", "1,502")
    c.metric("Passengers our models learned from", "891")
    nav(next_label="🚢 Board the ship", next_page=2)


# ------------------------------------------------------------- page 2
def page_passengers():
    st.header("Who is travelling?")
    with st.container(border=True):
        st.subheader("You, the lead passenger")
        c1, c2, c3 = st.columns(3)
        with c1:
            bound(st.text_input, "First name", "first", "")
            bound(st.text_input, "Surname", "surname", "")
        with c2:
            bound(st.radio, "Sex", "sex", "male", options=["male", "female"], horizontal=True)
            unknown = bound(st.checkbox, "Age unknown", "lead_unknown", False)
            age = bound(st.slider, "Age", "lead_age", 30, min_value=0, max_value=80,
                        disabled=unknown)
        with c3:
            adult = unknown or age >= 16
            bound(st.toggle, "Married", "married", False, disabled=not adult,
                  help="Used for the title, as in 1912: Mrs or Miss for women")

    alone = bound(st.toggle, "I am travelling alone", "alone", True)
    if not alone:
        st.caption("Everyone below shares your ticket and surname, as families did in 1912.")
        ids = st.session_state.comp_ids
        for n, c in enumerate(ids):
            with st.container(border=True):
                a, b, cc, d, e = st.columns([2, 2, 2, 3, 1])
                with a:
                    bound(st.text_input, "First name", f"c{c}_first", "")
                with b:
                    bound(st.selectbox, "Relation to you", f"c{c}_rel", "Child",
                          options=P.RELATIONS)
                with cc:
                    bound(st.radio, "Sex", f"c{c}_sex", "female",
                          options=["male", "female"], horizontal=True)
                with d:
                    u = bound(st.checkbox, "Age unknown", f"c{c}_unknown", False)
                    bound(st.slider, "Age", f"c{c}_age", 8, min_value=0, max_value=80,
                          disabled=u)
                if e.button("Remove", key=f"rm_{c}"):
                    ids.remove(c)
                    st.rerun()
        full = len(ids) + 1 >= P.MAX_GROUP
        if st.button("➕ Add a companion", disabled=full):
            ids.append(st.session_state.next_comp_id)
            st.session_state.next_comp_id += 1
            st.rerun()
        if full:
            st.info(f"The largest real group on the Titanic had {P.MAX_GROUP} people.")

    errors = group_errors(people_from_store())
    for err in errors:
        st.warning(err)
    nav(back=1, next_label="Go to the ticket office →", next_page=3, next_ok=not errors)


# ------------------------------------------------------------- page 3
def page_ticket_office():
    office = get_office()
    st.header("Ticket office")
    st.caption("Every offer is a real 1912 ticket from the passenger list: its price per "
               "person, port and cabin come together, exactly as they were sold.")
    pclass = bound(st.radio, "Choose your class", "pclass", 3, options=[1, 2, 3],
                   horizontal=True, format_func=lambda c: CLASS_NAME[c])
    s = office.stats.loc[pclass]
    st.caption(f"{CLASS_NAME[pclass]} in 1912: £{s.fare_min:.0f} to £{s.fare_max:.0f} per "
               f"person (median £{s.fare_med:.2f}) | a cabin was recorded for "
               f"{s.cabin_rate:.0%} of tickets")

    ss = st.session_state
    if ss.offers_class != pclass:
        ss.offers, ss.offers_class, ss.chosen = office.offers(pclass), pclass, None
    if st.button("🎲 Show me new offers"):
        ss.offers, ss.chosen = office.offers(pclass), None

    n = len(people_from_store())
    cols = st.columns(len(ss.offers))
    for i, (col, offer) in enumerate(zip(cols, ss.offers)):
        chosen = ss.chosen == i
        with col.container(border=True):
            st.markdown(f"**{offer['label']}**")
            st.markdown(f"### £{offer['fare_pp']:.2f} per person")
            st.write(f"Total for {n}: £{offer['fare_pp'] * n:.2f}")
            st.write(f"⚓ Boards at {offer['port']}")
            st.write(f"🛏️ Cabin on deck {offer['deck']}" if offer["has_cabin"]
                     else "🛏️ No cabin recorded (shared berths)")
            if st.button("✅ Chosen" if chosen else "Choose this ticket", key=f"offer_{i}",
                         type="primary" if chosen else "secondary", width="stretch"):
                ss.chosen = i
                st.rerun()
    nav(back=2, next_label="Print my boarding pass →", next_page=4,
        next_ok=ss.chosen is not None,
        help_text=None if ss.chosen is not None else "Choose a ticket first")


# ------------------------------------------------------------- page 4
def page_boarding_pass():
    group = build_current_group()
    offer = chosen_offer()
    pclass = val("pclass", 3)
    st.header("Your boarding pass")
    rows_html = "".join(
        f"<tr><td>{r.Name}</td><td>{r.Relation}</td>"
        f"<td>{'unknown' if pd.isna(r.Age) else int(r.Age)}</td>"
        f"<td>{r.Cabin if isinstance(r.Cabin, str) else 'none'}</td></tr>"
        for r in group.itertuples())
    st.markdown(f"""
<div style="border:2px solid {NAVY};outline:1px solid {BRASS};outline-offset:-8px;border-radius:14px;padding:24px 28px;background:{CREAM};color:{NAVY}">
  <div style="display:flex;justify-content:space-between;flex-wrap:wrap;gap:10px">
    <div><b style="font-family:{HEADING};font-size:1.45em;letter-spacing:3px">R.M.S. TITANIC</b><br>
      <span style="font-size:0.85em">White Star Line · April 1912</span></div>
    <div>Ticket <b>{st.session_state.ticket}</b><br><b>{CLASS_NAME[pclass]}</b></div>
    <div>Boards at<br><b>{offer["port"]}</b></div>
    <div>Fare<br><b>£{offer["fare_pp"] * len(group):.2f}</b>
      ({len(group)} × £{offer["fare_pp"]:.2f})</div>
  </div>
  <table style="width:100%;margin-top:16px;border-collapse:collapse">
    <tr style="text-align:left;border-bottom:1px solid {NAVY}">
      <th>Passenger</th><th>Relation</th><th>Age</th><th>Cabin</th></tr>
    {rows_html}
  </table>
</div>""", unsafe_allow_html=True)

    facts = get_facts()
    for r in group.itertuples():
        msg = facts.age_check(r.Title, pclass, None if pd.isna(r.Age) else int(r.Age))
        if msg:
            st.warning(f"{r.Name}: {msg}")

    st.write("")
    with st.container(border=True):
        lead = val("first", "") or "the lead passenger"
        st.markdown(f"**🎯 Guess first:** how likely do you think **{lead}** is to survive?")
        bound(st.slider, "Your guess (%)", "guess", 50, min_value=0, max_value=100,
              label_visibility="collapsed")

    def set_sail():
        pr = get_predictor()
        g = build_current_group()
        o = chosen_offer()
        ppl = people_from_store()
        ss = st.session_state
        ss.result_id += 1
        ss.result = {
            "id": ss.result_id,
            "people": ppl,
            "together": pr.predict(g),
            "alone": (pr.predict_alone(ppl, val("pclass", 3), o["port"], o["fare_pp"],
                                       o["has_cabin"], o["deck"], ss.ticket)
                      if len(ppl) > 1 else None),
            "original": {"pclass": val("pclass", 3), "port": o["port"],
                         "fare_pp": o["fare_pp"], "has_cabin": o["has_cabin"],
                         "deck": o["deck"], "together": len(ppl) > 1},
            "guess": val("guess", 50),
            "scored": False,
        }
        go(5)

    st.write("")
    left, _, right = st.columns([1, 3, 1.4])
    left.button("← Back", on_click=go, args=(3,), width="stretch")
    right.button("⚓ Set sail", type="primary", on_click=set_sail, width="stretch")


# ------------------------------------------------------------- page 5
def stamp(p):
    ok = p >= 0.5
    colour, text = (GREEN, "SURVIVED") if ok else (RED, "LOST AT SEA")
    return (f'<div style="display:inline-block;border:3px solid {colour};color:{colour};'
            f'padding:4px 12px;border-radius:6px;font-weight:800;letter-spacing:2px;'
            f'transform:rotate(-6deg);font-size:1.05em;margin:10px 0 18px;'
            f'font-family:{HEADING};background:rgba(255,255,255,0.35)">{text}</div>')


def gauge(p):
    colour = GREEN if p >= 0.5 else RED
    return (f'<div style="background:{TRACK};border-radius:10px;height:16px;width:100%;'
            f'position:relative;margin:6px 0">'
            f'<div style="background:{colour};width:{p * 100:.0f}%;height:16px;border-radius:10px"></div>'
            f'<div style="position:absolute;left:50%;top:-3px;height:22px;border-left:2px dashed {NAVY}"></div>'
            f'</div>')


def bars(alone, together):
    def bar(label, p, colour):
        return (f'<div style="display:flex;align-items:center;gap:8px;margin:3px 0">'
                f'<div style="width:78px;font-size:0.85em">{label}</div>'
                f'<div style="flex:1;background:{TRACK};border-radius:6px;height:12px">'
                f'<div style="background:{colour};width:{p * 100:.0f}%;height:12px;border-radius:6px"></div></div>'
                f'<div style="width:42px;text-align:right;font-size:0.85em">{p:.0%}</div></div>')
    return bar("Alone", alone, "#8a8f9c") + bar("Together", together, NAVY)


def page_results():
    res = st.session_state.result
    if res is None:
        st.info("No prediction yet.")
        nav(back=4)
        return
    together, alone = res["together"], res["alone"]
    n = len(together)

    st.header("Your fate")
    model = bound(st.radio, "Model", "model", "CatBoost", options=list(P.MODELS),
                  horizontal=True,
                  help="Our three best models, ordered CatBoost (best Kaggle score), Soft "
                       "Voting (most trustworthy percentages) and SVM. Soft Voting averages "
                       "5 models: Logistic Regression, SVM, Random Forest, Gradient Boosting "
                       "and a neural network. They are statistically tied, so if they "
                       "disagree, the prediction is uncertain.")
    lead_p = float(together.iloc[0][model])
    pts = L.guess_points(res["guess"], lead_p)
    st.markdown(f"""<div style="border:1px solid {BRASS};border-left:6px solid {BRASS};
border-radius:10px;padding:12px 16px;background:rgba(166,124,46,0.08)">
🎯 You guessed <b>{res['guess']}%</b> for {together.iloc[0]['Name']}.
{model} says <b>{lead_p:.0%}</b>. Guess score: <b style="font-family:{HEADING};font-size:1.2em">{pts} / 100</b><br>
<span style="font-size:0.9em;opacity:0.85">You start with 100 points and lose 1 for every percentage
point you were off. You were <b>{abs(res['guess'] - round(lead_p * 100)):.0f} points</b> off.</span>
</div>""", unsafe_allow_html=True)
    if not res["scored"]:
        get_scoreboard().append({"id": f"{id(st.session_state)}-{res['id']}",
                                 "Player": val("first", "") or "Anonymous",
                                 "Guess": f"{res['guess']}%", "Model said": f"{lead_p:.0%}",
                                 "Guess points": pts, "Iceberg changes": None,
                                 "Iceberg points": None})
        res["scored"] = True
    survivors = int((together[model] >= 0.5).sum())
    st.subheader(f"{survivors} of {n} traveller{'s survive' if n > 1 else ' survives'}"
                 f" according to {model}")

    per_row = min(n, 3)
    for start in range(0, n, per_row):
        cols = st.columns(per_row)
        for col, i in zip(cols, range(start, min(start + per_row, n))):
            row = together.iloc[i]
            p = float(row[model])
            with col.container(border=True):
                age = "age unknown" if pd.isna(row["Age"]) else f"age {int(row['Age'])}"
                st.markdown(f"**{row['Name']}**  \n{row['Relation']} · {age}")
                st.markdown(f'<div style="font-family:{HEADING};font-size:2.6em;font-weight:800;color:{NAVY}">{p:.0%}</div>'
                            + gauge(p) + stamp(p), unsafe_allow_html=True)
                if not row["Models agree"]:
                    st.warning("The three models disagree: low confidence.")
                if n > 1 and alone is not None:
                    a = float(alone.iloc[i][model])
                    d = (p - a) * 100
                    st.markdown("**Alone vs together**" + bars(a, p), unsafe_allow_html=True)
                    if abs(d) < 2:
                        st.caption("Travelling with your group makes almost no difference.")
                    elif d > 0:
                        st.caption(f"+{d:.0f} pts thanks to your group")
                    else:
                        st.caption(f"{d:.0f} pts compared with travelling alone")

                facts = get_facts()
                a_p = float(alone.iloc[i][model]) if (n > 1 and alone is not None) else None
                with st.expander("Why?"):
                    for line in L.reasons(row, p, a_p, res["original"]["pclass"],
                                          res["original"]["has_cabin"]):
                        st.write(line)
                    for line in facts.facts_for(row["Sex"],
                                                None if pd.isna(row["Age"]) else row["Age"],
                                                res["original"]["pclass"]):
                        st.caption("📜 " + line)

    st.caption("The models show what they learned from the 1912 passenger list. That is "
               "an association, not proof of cause: 1st class helped mainly because its "
               "cabins were closer to the lifeboats.")

    with st.expander("All three models side by side"):
        table = together[["Name"] + list(P.MODELS)].copy()
        for m in P.MODELS:
            table[m] = (table[m] * 100).round(0).astype(int).astype(str) + "%"
        st.dataframe(table, hide_index=True, width="stretch")

    st.write("")
    l1, l2 = st.columns(2)
    l1.button("🧪 Open the what-if lab", type="primary", on_click=go, args=(6,),
              width="stretch")
    l2.button("📊 How good are the models?", on_click=go, args=(7,), width="stretch")
    a, b, c = st.columns(3)
    a.button("👥 Edit passengers", on_click=go, args=(2,), width="stretch")
    b.button("🎫 Change my ticket", on_click=go, args=(3,), width="stretch")
    c.button("🔄 Start again", on_click=reset, width="stretch")


# ------------------------------------------------------------- page 6 (bonus)
def page_lab():
    res = st.session_state.result
    if res is None:
        st.info("Set sail first, then come back to the lab.")
        nav(back=4)
        return
    pr, office = get_predictor(), get_office()
    people, together, rid = res["people"], res["together"], res["id"]
    model = val("model", "CatBoost")

    st.header("🧪 What-if lab")
    st.caption(f"Change the 1912 circumstances and watch the chance move ({model}). "
               "Your sex and companions' details stay as they are.")
    names = list(together["Name"])
    idx = names.index(bound(st.selectbox, "Traveller", f"lab{rid}_who", names[0],
                            options=names))
    row = together.iloc[idx]
    orig = dict(res["original"], age=people[idx]["age"])
    orig_p = float(row[model])

    k = f"lab{rid}_{idx}"
    c1, c2, c3 = st.columns(3)
    with c1:
        pclass = bound(st.radio, "Class", f"{k}_pclass", orig["pclass"], options=[1, 2, 3],
                       horizontal=True, format_func=lambda c: CLASS_NAME[c])
        port = bound(st.selectbox, "Port", f"{k}_port", orig["port"], options=list(P.PORTS))
    with c2:
        has_cabin = bound(st.toggle, "Cabin recorded", f"{k}_cabin", orig["has_cabin"])
        together_on = bound(st.toggle, "Travel with my group", f"{k}_together",
                            orig["together"], disabled=len(people) == 1)
    with c3:
        if orig["age"] is None:
            st.write("Age unknown: the lab keeps it unknown.")
            age = None
        else:
            age = bound(st.slider, "Age", f"{k}_age", int(orig["age"]),
                        min_value=0, max_value=80)

    s = {"pclass": pclass, "port": port, "fare_pp": L.fare_for(orig, pclass, office),
         "has_cabin": has_cabin,
         "deck": (orig["deck"] if (pclass == orig["pclass"] and orig["deck"])
                  else L.TYPICAL_DECK[pclass]),
         "together": together_on, "age": age}
    p_now = L.scenario_prob(pr, people, idx, s, model, st.session_state.ticket)
    changes = L.changes_between(orig, s)

    m1, m2, m3 = st.columns(3)
    m1.metric("Original chance", f"{orig_p:.0%}")
    m2.metric("Chance now", f"{p_now:.0%}", f"{(p_now - orig_p) * 100:+.0f} pts")
    m3.metric("Changes made", len(changes))

    # history of attempts
    hist = st.session_state.lab_history.setdefault(k, [{"Attempt": 0, "Chance": orig_p * 100,
                                                        "Changes": 0}])
    if abs(hist[-1]["Chance"] - p_now * 100) > 1e-9 or hist[-1]["Changes"] != len(changes):
        hist.append({"Attempt": len(hist), "Chance": p_now * 100, "Changes": len(changes)})
    hdf = pd.DataFrame(hist)
    line = alt.Chart(hdf).mark_line(point=True, color=NAVY).encode(
        x=alt.X("Attempt:Q", axis=alt.Axis(tickMinStep=1)),
        y=alt.Y("Chance:Q", scale=alt.Scale(domain=[0, 100]), title="Survival chance (%)"),
        tooltip=["Attempt", alt.Tooltip("Chance:Q", format=".0f"), "Changes"])
    rule = alt.Chart(pd.DataFrame({"y": [50]})).mark_rule(strokeDash=[6, 4], color=RED).encode(y="y")
    st.altair_chart(line + rule, width="stretch")

    # game: beat the iceberg (or find the weak spot if already safe)
    with st.container(border=True):
        if orig_p < 0.5:
            st.markdown("**🧊 Beat the iceberg:** get above 50% with as few changes as possible.")
            won = p_now >= 0.5
        else:
            st.markdown("**🕳️ Find the weak spot:** already safe. What would push the chance "
                        "below 50%, with as few changes as possible?")
            won = p_now < 0.5
        if won and changes:
            pts = L.iceberg_points(len(changes))
            st.success(f"{L.badge(len(changes))}: done with {len(changes)} change"
                       f"{'s' if len(changes) > 1 else ''} ({', '.join(changes)}). "
                       f"{pts} points!")
            entry_id = f"{id(st.session_state)}-{rid}"
            for e in get_scoreboard():
                if e["id"] == entry_id and (e["Iceberg changes"] is None
                                            or len(changes) < e["Iceberg changes"]):
                    e["Iceberg changes"], e["Iceberg points"] = len(changes), pts
        elif not changes:
            st.caption("Change something above to start.")
        else:
            st.caption("Not yet. Keep trying.")

    # is it possible?
    if st.button("🔎 Is it possible? Find the best chance for this traveller"):
        with st.spinner("Trying every class, port, cabin and group combination..."):
            best = L.best_possible(pr, office, people, idx, orig, model,
                                   st.session_state.ticket)
        top = best.iloc[0]
        verdict = ("can make it" if top["probability"] >= 0.5
                   else "stays below 50% even in the best case")
        st.markdown(f"**Best possible: {top['probability']:.0%}** "
                    f"({CLASS_NAME[int(top['pclass'])]}, {top['port']}, "
                    f"{'cabin' if top['has_cabin'] else 'no cabin'}, "
                    f"{'with group' if top['together'] else 'alone'}). "
                    f"{row['Name']} {verdict}.")
        if top["probability"] < 0.5:
            st.caption("This is 'women and children first' in numbers: for some travellers "
                       "no ticket in 1912 was good enough.")
        show = best.head(6).copy()
        show["Scenario"] = show.apply(lambda r: f"{CLASS_NAME[int(r.pclass)]} · {r.port} · "
                                      f"{'cabin' if r.has_cabin else 'no cabin'} · "
                                      f"{'with group' if r.together else 'alone'}", axis=1)
        show["Chance"] = (show["probability"] * 100).round(0).astype(int).astype(str) + "%"
        st.dataframe(show[["Scenario", "Chance", "changes"]].rename(
            columns={"changes": "Changes"}), hide_index=True, width="stretch")

    # scoreboard
    st.subheader("🏆 Scoreboard")
    board = pd.DataFrame(get_scoreboard())
    if board.empty:
        st.caption("No players yet.")
    else:
        board["Total"] = board["Guess points"] + board["Iceberg points"].fillna(0)
        board = board.drop(columns="id").sort_values("Total", ascending=False)
        board[["Iceberg changes", "Iceberg points"]] = (
            board[["Iceberg changes", "Iceberg points"]].astype("object").fillna("–"))
        st.dataframe(board, hide_index=True, width="stretch")

    nav(back=5, next_label="📊 Model lab →", next_page=7)


# ------------------------------------------------------------- page 7 (bonus)
@st.cache_data
def read_csv(rel):
    path = os.path.join(RESULTS, rel)
    return pd.read_csv(path) if os.path.exists(path) else None


def missing(name, script):
    st.info(f"{name} not found. Run `python {script}` from the Imp v.2 folder first.")


def page_model_lab():
    st.header("📊 Model lab")
    st.markdown(f"""<div style="border-left:5px solid {BRASS};padding:8px 14px;background:rgba(166,124,46,0.08);border-radius:8px">
<b>What is a group?</b> Passengers who travelled together: everyone on the <b>same ticket</b>,
or with the <b>same surname and the same fare</b> (families on separate tickets).
Families and friends mostly survived or died together, so for each passenger the models
also look at what happened to the <i>other</i> known members of their group, never at the
passenger's own fate. These <b>group features</b> are our main contribution: they add
9 to 11 correct passengers on Kaggle.</div>""", unsafe_allow_html=True)
    st.write("")
    t1, t2, t3, t4, t5 = st.tabs(["Scores", "Group effect", "Reliability",
                                  "Honest evaluation", "How it works"])

    with t1:
        rank, kag = read_csv("group_comparison/ranking_with_group.csv"), read_csv("kaggle_scores.csv")
        if rank is None or kag is None:
            missing("Scores", "group_comparison.py")
        else:
            app = kag[kag["Group features"] == "Yes"].merge(
                rank.assign(Model=rank["Model"].str.replace(" + Group", "", regex=False)),
                on="Model")
            show = pd.DataFrame({
                "Model": app["Model"],
                "Robust CV (50 folds)": (app["Mean_Acc"] * 100).round(1).astype(str) + "% ± "
                                        + (app["Std_Acc"] * 100).round(1).astype(str),
                "Kaggle test score": app["Kaggle score"].map("{:.5f}".format),
                "Correct of 418": app["Correct of 418"],
                "Log loss": app["LogLoss"].round(3), "Brier": app["Brier"].round(3)})
            show = show.set_index("Model").loc[list(P.MODELS)].reset_index()
            st.dataframe(show, hide_index=True, width="stretch")
            st.caption("Order: CatBoost has the best Kaggle score, Soft Voting the most "
                       "trustworthy percentages (lowest log loss and Brier), SVM is third on both. "
                       "Lower log loss and Brier mean more trustworthy percentages. The three "
                       "models are statistically tied in CV and on Kaggle (a 418-passenger "
                       "test has an uncertainty of about ±4 points).")
            k = kag.assign(Label=kag["Model"] + kag["Group features"].map(
                {"Yes": " + Group", "No": ""}))
            bars = alt.Chart(k).mark_bar(clip=True, size=22).encode(
                x=alt.X("Kaggle score:Q", scale=alt.Scale(domain=[0.75, 0.80], zero=False),
                        title="Kaggle test score"),
                y=alt.Y("Label:N", sort="-x", title=None, axis=alt.Axis(labelLimit=220)),
                color=alt.condition(alt.datum["Group features"] == "Yes",
                                    alt.value(NAVY), alt.value("#8a8f9c")),
                tooltip=["Label", "Kaggle score", "Correct of 418"])
            text = bars.mark_text(align="left", dx=4, color=NAVY).encode(
                text=alt.Text("Kaggle score:Q", format=".5f"))
            bars = (bars + text).properties(height=240)
            st.altair_chart(bars, width="stretch")

            st.markdown("**Inside Soft Voting:** five models vote with equal weight. Each one "
                        "gives a survival probability, and Soft Voting reports their average.")
            st.dataframe(pd.DataFrame({
                "Member": ["Logistic Regression", "SVM (RBF)", "Random Forest",
                           "Gradient Boosting", "MLP (Deep neural network, 64-32-16)"],
                "Family": ["Linear", "Support vector machine", "Bagging (trees)",
                           "Boosting (trees)", "Neural network"],
                "Inputs": ["PCA components keeping 90% of the variance",
                           "17 features (all except the extra age and fare features)",
                           "19 features (all except the extra age features)",
                           "All 22 features", "All 22 features"],
            }), hide_index=True, width="stretch")
            st.caption("Each member is the best model of its family at seed 1912. All five "
                       "also receive the 6 group features.")

    with t2:
        ba = read_csv("group_comparison/before_vs_after.csv")
        if ba is None:
            missing("Group comparison", "group_comparison.py")
        else:
            ba = ba.assign(Model=ba["Model"].replace({"Gender Baseline": "Gender rule → WCG rule"}))
            long = pd.concat([
                ba.assign(Version="Without group", Accuracy=ba["Acc before"]),
                ba.assign(Version="With group", Accuracy=ba["Acc after"])])
            order = list(ba.sort_values("Acc after", ascending=False)["Model"])
            base = alt.Chart(long).encode(
                y=alt.Y("Model:N", sort=order, title=None, axis=alt.Axis(labelLimit=220)))
            lines = base.mark_line(color=TRACK, strokeWidth=5).encode(
                x=alt.X("Accuracy:Q", scale=alt.Scale(domain=[0.78, 0.86], zero=False),
                        title="Robust CV accuracy (50 folds)", axis=alt.Axis(format="%")),
                detail="Model:N")
            dots = base.mark_point(filled=True, size=160, opacity=1).encode(
                x="Accuracy:Q",
                color=alt.Color("Version:N", scale=alt.Scale(domain=["Without group", "With group"],
                                                             range=["#8a8f9c", NAVY]),
                                legend=alt.Legend(orient="top", title=None)),
                tooltip=["Model", "Version", alt.Tooltip("Accuracy:Q", format=".2%")])
            st.altair_chart((lines + dots).properties(height=280), width="stretch")
            tab = ba[["Model", "Gain (pp)", "Folds improved", "Folds worse",
                      "p (corrected t-test)", "p Holm"]].round({"Gain (pp)": 2,
                                                                 "p (corrected t-test)": 3,
                                                                 "p Holm": 3})
            st.dataframe(tab, hide_index=True, width="stretch")
            st.markdown("**On Kaggle:** with group features every model gets **9 to 11 more "
                        "passengers right** (+2.2 to +2.6 pts). Without them, the models are no "
                        "better than the gender rule (320 to 322 against 320).")

    with t3:
        rel = read_csv("calibration/reliability_table.csv")
        if rel is None:
            missing("Reliability data", "calibration_report.py")
        else:
            m = st.radio("Model", [x for x in P.MODELS if x in set(rel["Model"])], horizontal=True,
                         key="ml_rel_model")
            r = rel[rel["Model"] == m]
            diag = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(
                strokeDash=[6, 4], color=BRASS).encode(x="x:Q", y="y:Q")
            pts = alt.Chart(r).mark_line(point=alt.OverlayMarkDef(filled=True, size=90),
                                         color=NAVY).encode(
                x=alt.X("Predicted:Q", scale=alt.Scale(domain=[0, 1]), title="Predicted chance",
                        axis=alt.Axis(format="%")),
                y=alt.Y("Actual:Q", scale=alt.Scale(domain=[0, 1]), title="Actual survival rate",
                        axis=alt.Axis(format="%")),
                tooltip=["Bin", alt.Tooltip("Predicted:Q", format=".0%"),
                         alt.Tooltip("Actual:Q", format=".0%"), "Passengers"])
            st.altair_chart((diag + pts).properties(height=380), width="stretch")
            st.markdown("""**How to read it:** passengers are sorted into 10 bins by their predicted
chance (0-10%, 10-20%, ...). Each dot shows a bin's average prediction (across) against how
many of those passengers really survived (up). On the dashed line, the model is honest:
of all passengers it gives about 30%, about 30% survived. A dot **above** the line means the
model was too pessimistic for that bin, **below** means too optimistic. Every passenger is
predicted by a model that never saw them (out-of-fold), so this is a fair check.""")

    with t4:
        rep, curse = None, read_csv("seed_stability/winners_curse_seed1912.csv")
        path = os.path.join(RESULTS, "seed_stability", "stability_report.json")
        if os.path.exists(path):
            rep = json.load(open(path))
        if rep is None or curse is None:
            missing("Seed study", "seed_stability.py")
        else:
            a, b, c = st.columns(3)
            a.metric("Winner on the folds it was chosen on", f"{rep['seed1912_winner_on_its_own_folds']:.1%}")
            b.metric("Same model on fresh folds", f"{rep['seed1912_winner_on_other_folds_mean']:.1%}",
                     f"{-rep['optimism_pp']:.1f} pts")
            c.metric("Test predictions flipping between seeds",
                     rep["test_passengers_flipping_between_seed_winners"])
            st.markdown("""**The winner's curse:** we tried about 100 combinations of model and
features and kept the one with the highest score on the same 5 folds. Part of that top score
is luck: the winner was partly chosen *because* these folds happened to suit it. Scored again
on new folds, the same model drops by about 1 point. So the score of a winner, measured where
it was picked, is too optimistic. That is why our final numbers come from 50 fresh folds that
were never used to choose anything.""")
        py = None
        pypath = os.path.join(P.ROOT, "pycaret_benchmark", "results", "all_seeds_accuracy_table.csv")
        if os.path.exists(pypath):
            py = pd.read_csv(pypath)
            st.markdown("**AutoML Benchmark with PyCaret**")
            seed_cols = [c for c in py.columns if c not in ("Approach", "Mean", "Std")]
            styled = (py.style.format({c: "{:.4f}" for c in py.columns if c != "Approach"})
                      .highlight_max(subset=seed_cols + ["Mean"], axis=0,
                                     props=f"background-color: {BRASS}; color: white; font-weight: 700"))
            st.dataframe(styled, hide_index=True, width="stretch")
            st.caption("Columns 7 to 2026 are the seeds. The highlighted cell is the best "
                       "approach for that seed (and for the mean).")

    with t5:
        st.markdown(f"""
| Step | What happens | Leakage safeguard |
|---|---|---|
| 1. Data | Kaggle train (891) and test (418) passengers | Test labels are never seen |
| 2. Missing values | Age from the median of the same title and class, port and fare from class statistics, cabin as a flag | Learned inside each training fold |
| 3. Features | Title, family size, ticket group size, fare per person, deck, interactions | Ticket counts use no labels |
| 4. Group features | Survival of the *other* known members of the passenger's ticket or family | Own label never used, validation never sees its own outcomes (unit-tested) |
| 5. Models | 21 models and 4 ensembles compared, top 5 re-scored on 50 fresh folds, 5 seeds | Winner's curse measured and corrected |
| 6. App | Soft Voting, CatBoost and SVM (RBF) with group features | Same saved pipelines as the Kaggle submissions |
""")
    nav(back=5)


# ------------------------------------------------------------------ main
init_state()
inject_css()
header()
{1: page_welcome, 2: page_passengers, 3: page_ticket_office,
 4: page_boarding_pass, 5: page_results, 6: page_lab,
 7: page_model_lab}[st.session_state.page]()

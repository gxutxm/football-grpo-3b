"""
"Chat with the data": a small scouting search over data/players_clean.csv.

Pipeline (each step visible in the app):
  1. Question  -> filters   the language model turns plain English into a fixed JSON filter;
                            code checks every field; if the model's JSON is unusable, simple rules are used.
  2. Filters   -> players   pandas searches the database (exact, never made up).
  3. Players   -> answer    a short table (at most 8 rows) goes to the model for the reasoning step.

Limits (stated in the app): no market values or transfer fees in our data; 2018-19 to 2022-23 count all
competitions, 2024-25 counts the league only.
"""

import json
import re

import pandas as pd

DATA = "data/players_clean.csv"
NUM_COLS = ["minutes", "goals", "assists", "xg", "xag", "pk_goals", "prog_passes", "prog_carries", "mp", "starts"]
POSITIONS = {"FW": ["striker", "forward", "attacker", "centre-forward", "center forward", "winger", "number 9", "fw"],
             "MF": ["midfielder", "midfield", "playmaker", "mf"],
             "DF": ["defender", "centre-back", "center back", "full-back", "fullback", "wing-back", "df"],
             "GK": ["goalkeeper", "keeper", "gk"]}
SORTABLE = ["goals", "assists", "goals_plus_assists", "xg", "goals_per90", "assists_per90", "ga_per90",
            "minutes", "age", "prog_passes"]
FIELDS = {"season": str, "competitions": str, "position": str, "league": str, "club": str,
          "min_goals": float, "max_goals": float, "min_assists": float, "min_age": float, "max_age": float,
          "min_minutes": float, "sort_by": str, "top_n": int}
UNSUPPORTED = {"market value": r"market value|valued|price|fee|€|\$|£|million|\d+\s*(m|mil|mn)\b|wage|salary|contract",
               "nationality": r"\bnationality\b|\bnational team\b"}

PARSE_SYSTEM = (
    "You convert a football scouting question into a JSON filter. Output only JSON, no other text.\n"
    "Keys (use null when the question does not say): season (like \"2021-22\"), position (FW, MF, DF or GK), "
    "league (Premier League, La Liga, Serie A, Bundesliga or Ligue 1), club, min_goals, max_goals, min_assists, "
    "min_age, max_age, min_minutes, sort_by (one of: " + ", ".join(SORTABLE) + "), top_n.\n"
    "Example: \"strikers under 24 with 15+ goals in Serie A 2021-22\" -> "
    "{\"season\": \"2021-22\", \"position\": \"FW\", \"league\": \"Serie A\", \"club\": null, \"min_goals\": 15, "
    "\"max_goals\": null, \"min_assists\": null, \"min_age\": null, \"max_age\": 23, \"min_minutes\": null, "
    "\"sort_by\": \"goals\", \"top_n\": 8}"
)


# ---------------------------------------------------------------- data
def load(path=DATA):
    """One row per player and season (a player who moved clubs mid-season has his stats added up)."""
    df = pd.read_csv(path)
    num = [c for c in NUM_COLS if c in df.columns]
    agg = {c: "sum" for c in num}
    agg.update({"club": lambda s: " / ".join(dict.fromkeys(s.astype(str))),
                "league": lambda s: " / ".join(dict.fromkeys(s.astype(str))),
                "pos": "first", "age": "max", "competitions": "first"})
    keys = ["season", "player"] + (["nation"] if "nation" in df.columns else [])
    df = df.groupby(keys, dropna=False, as_index=False).agg(agg)
    m90 = df["minutes"].where(df["minutes"] > 0) / 90
    df["goals_plus_assists"] = df["goals"] + df["assists"]
    df["goals_per90"] = (df["goals"] / m90).round(2)
    df["assists_per90"] = (df["assists"] / m90).round(2)
    df["ga_per90"] = (df["goals_plus_assists"] / m90).round(2)
    return df


def seasons(df):
    return sorted(df["season"].astype(str).unique())


# ---------------------------------------------------------------- step 1: question -> filters
def extract_json(text):
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def normalize_season(s, available):
    """'2021/22', '2021-2022', '21-22', '2022' -> '2021-22' if that season exists, else None."""
    if s is None:
        return None
    s = str(s)
    m = re.search(r"(\d{2,4})\s*[-/–]\s*(\d{2,4})", s)
    if m:
        a, b = m.groups()
        a = int(a) if len(a) == 4 else 2000 + int(a)
        label = f"{a}-{str(int(b) % 100).zfill(2)}"
    else:
        m = re.search(r"(20\d{2})", s)
        if not m:
            return None
        y = int(m.group(1))       # a single year means the season that ends in it
        label = f"{y - 1}-{str(y % 100).zfill(2)}"
    return label if label in available else f"NOT AVAILABLE ({label})"


def clean_filters(raw, available, question=""):
    """Keep only known keys with the right types; record every change in notes."""
    notes, f = [], {}
    raw = raw or {}
    for k, typ in FIELDS.items():
        v = raw.get(k)
        if v in (None, "", "null", "None"):
            continue
        try:
            f[k] = typ(v) if typ is not str else str(v).strip()
        except (TypeError, ValueError):
            notes.append(f"ignored {k}={v!r} (not a {typ.__name__})")
    if "season" in f:
        f["season"] = normalize_season(f["season"], available)
    if "position" in f:
        word = f["position"].lower().strip()
        p = next((c for c, ws in POSITIONS.items() if word.rstrip("s") in ws or word in ws), word.upper()[:2])
        if p not in POSITIONS:
            notes.append(f"ignored position={f['position']!r}")
            f.pop("position")
        else:
            f["position"] = p
    if f.get("sort_by") not in SORTABLE:
        if "sort_by" in f:
            notes.append(f"ignored sort_by={f['sort_by']!r}")
        f["sort_by"] = "goals"
    f["top_n"] = max(1, min(int(f.get("top_n") or 8), 8))
    if f.get("competitions") not in (None, "all", "league"):
        notes.append(f"ignored competitions={f.pop('competitions')!r}")
    if re.search(r"all competitions|including (cups|europe)", question, re.I):
        f["competitions"] = "all"
    elif re.search(r"league only|in the league\b|league goals", question, re.I):
        f["competitions"] = "league"
    m = re.search(r"\btop\s*(\d+)\b|\b(\d+)\s*best\b", question, re.I)
    if m:
        f["top_n"] = max(1, min(int(next(g for g in m.groups() if g)), 8))
    for name, pat in UNSUPPORTED.items():
        if re.search(pat, question, re.I):
            notes.append(f"our data has no {name}: that part of the question was not applied")
    return f, notes


def rule_filters(q, available):
    """Fallback when the model's JSON is unusable: simple patterns for the common cases."""
    ql = q.lower()
    f = {}
    m = re.search(r"(\d+)\s*\+\s*goals|(?:at least|more than|over|minimum of)\s*(\d+)\s*goals|(\d+)\s*or more goals", ql)
    if m:
        n = next(g for g in m.groups() if g)
        f["min_goals"] = int(n) + (1 if "more than" in m.group(0) or "over" in m.group(0) else 0)
    m = re.search(r"(\d+)\s*\+\s*assists|(?:at least|more than|over)\s*(\d+)\s*assists", ql)
    if m:
        n = next(g for g in m.groups() if g)
        f["min_assists"] = int(n) + (1 if "more than" in m.group(0) or "over" in m.group(0) else 0)
    m = re.search(r"(?:under|younger than|below)\s*(\d{2})\b(?!\s*(?:goals|assists|m\b|mil))", ql)
    if m:
        f["max_age"] = int(m.group(1)) - 1
    m = re.search(r"(?:over|older than|above)\s*(\d{2})\s*(?:years|yrs|y/o)", ql)
    if m:
        f["min_age"] = int(m.group(1)) + 1
    for code, words in POSITIONS.items():
        if any(re.search(rf"\b{re.escape(w)}s?\b", ql) for w in words):
            f["position"] = code
            break
    for lg, pat in {"Premier League": r"premier|epl|england", "La Liga": r"la ?liga|spain",
                    "Serie A": r"serie ?a|italy", "Bundesliga": r"bundesliga|germany",
                    "Ligue 1": r"ligue ?1|france"}.items():
        if re.search(pat, ql):
            f["league"] = lg
            break
    m = re.search(r"(20\d{2}\s*[-/–]\s*\d{2,4}|\b\d{2}\s*[-/–]\s*\d{2}\b)", ql)
    if m:
        f["season"] = m.group(1)
    if "assist" in ql and "goal" not in ql:
        f["sort_by"] = "assists"
    if "per 90" in ql or "per game" in ql or "per match" in ql:
        f["sort_by"] = "goals_per90"
    return f


def parse_question(q, available, model_text=None):
    """model_text: the model's raw reply to PARSE_SYSTEM + q (None = rules only)."""
    raw = extract_json(model_text) if model_text else None
    source = "model"
    if not raw:
        raw, source = rule_filters(q, available), "rules"
    f, notes = clean_filters(raw, available, q)
    return f, notes, source


# ---------------------------------------------------------------- step 2: filters -> players
def search(df, f):
    d = df
    notes = []
    if f.get("season", "").startswith("NOT AVAILABLE"):
        return d.iloc[0:0], [f"season {f['season'][15:-1]} is not in our data "
                             f"(we have {', '.join(seasons(df))})"]
    if "season" in f:
        d = d[d["season"].astype(str) == f["season"]]
    else:
        notes.append("no season given: searched every season")
    if "competitions" in f:
        d = d[d["competitions"] == f["competitions"]]
        notes.append({"all": "all competitions: seasons 2018-19 to 2022-23 only (2024-25 has league stats only)",
                      "league": "league only: season 2024-25 only"}[f["competitions"]])
    if "position" in f:
        d = d[d["pos"].astype(str).str.contains(f["position"], na=False)]
    if "league" in f:
        d = d[d["league"].astype(str).str.contains(f["league"], case=False, regex=False, na=False)]
    if "club" in f:
        d = d[d["club"].astype(str).str.contains(f["club"], case=False, regex=False, na=False)]
    for k, col, op in [("min_goals", "goals", "ge"), ("max_goals", "goals", "le"),
                       ("min_assists", "assists", "ge"), ("min_age", "age", "ge"),
                       ("max_age", "age", "le"), ("min_minutes", "minutes", "ge")]:
        if k in f:
            d = d[getattr(d[col], op)(f[k])]
    if "min_minutes" not in f and f["sort_by"].endswith("per90"):
        d = d[d["minutes"] >= 900]
        notes.append("per-90 ranking: only players with 900+ minutes")
    asc = f["sort_by"] == "age"
    total = len(d)
    d = d.sort_values(f["sort_by"], ascending=asc)
    if "season" not in f and d["player"].duplicated().any():
        d = d.drop_duplicates("player")
        notes.append(f"each player shown once, at his best season by {f['sort_by'].replace('_', ' ')}")
    n_players = len(d)
    d = d.head(f["top_n"])
    notes.insert(0, f"{total} player-seasons match ({n_players} different players); showing {len(d)}")
    if (d["competitions"] == "league").any() and (d["competitions"] == "all").any():
        notes.append("mixes seasons: 2024-25 counts the league only, older seasons count all competitions")
    return d, notes


SHOW = ["player", "club", "season", "age", "pos", "minutes", "goals", "assists", "xg"]


def to_markdown(d, cols=None):
    cols = [c for c in (cols or ["player", "age", "minutes", "goals", "assists", "xg"]) if c in d.columns]
    head = [c.replace("_", " ").title() for c in cols]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for _, r in d.iterrows():
        vals = [f"{r[c]:g}" if isinstance(r[c], float) else str(r[c]) for c in cols]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


# ---------------------------------------------------------------- step 3: players -> reasoning question
FOLLOW_UPS = {
    "Most goals per 90 minutes": ("Which player scores the most goals per 90 minutes? "
                                  "Answer with the player's name only.", "goals_per90"),
    "Most goals plus assists per 90": ("Which player has the most goals plus assists per 90 minutes? "
                                       "Answer with the player's name only.", "ga_per90"),
    "Best finishing (goals minus xG)": ("Which player scored the most goals above his expected goals (goals minus xG)? "
                                        "Answer with the player's name only.", None),
}


def expected_answer(d, key):
    """The correct answer, computed by code, so the model's reply can be checked."""
    if d.empty:
        return None
    if key == "Best finishing (goals minus xG)":
        return d.loc[(d["goals"] - d["xg"]).idxmax(), "player"]
    num = {"goals_per90": d["goals"], "ga_per90": d["goals"] + d["assists"]}[FOLLOW_UPS[key][1]]
    return d.loc[(num / d["minutes"]).idxmax(), "player"]


# ---------------------------------------------------------------- player comparison over seasons
STOP = {"track", "trace", "show", "compare", "comparing", "graph", "chart", "plot", "season", "seasons", "last",
        "goals", "assists", "with", "against", "versus", "their", "his", "and", "over", "give", "draw", "how",
        "did", "the", "per", "minutes", "what", "about", "career", "form", "player", "players", "five", "years"}


def find_players(text, df, cutoff=0.8):
    """Player names mentioned in free text, tolerant of small spelling slips ('oyerzabal')."""
    import difflib
    names = df.groupby("player")["minutes"].sum().sort_values(ascending=False)
    by_key = {}
    for full in names.index:                                  # most minutes first wins a shared key
        parts = norm_name(full).split()
        for key in {parts[-1], norm_name(full)} if parts else ():
            by_key.setdefault(key, full)
    found = []
    words = [w for w in re.findall(r"[^\W\d_]+", norm_name(text)) if len(w) >= 4 and w not in STOP]
    for w in words:
        hit = difflib.get_close_matches(w, list(by_key), n=1, cutoff=cutoff)
        if hit and by_key[hit[0]] not in found:
            found.append(by_key[hit[0]])
    return found


def norm_name(s):
    import unicodedata
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"\s+", " ", re.sub(r"[^a-z ]", " ", s)).strip()


def history(df, players):
    """One row per player and season, oldest first."""
    h = df[df["player"].isin(players)].copy()
    h = h.sort_values(["player", "season"])
    return h[["player", "season", "competitions", "club", "minutes", "goals", "assists",
              "goals_plus_assists", "ga_per90", "goals_per90"]]


def trend_question(h, a, b):
    """Our trained 'trend' question type, built from the first and last season both players have."""
    common = sorted(set(h[h.player == a].season) & set(h[h.player == b].season) - {"2024-25"})
    if len(common) < 2:
        return None
    s0, s1 = common[0], common[-1]
    rows, change = [], {}
    for p in (a, b):
        r0 = h[(h.player == p) & (h.season == s0)].iloc[0]
        r1 = h[(h.player == p) & (h.season == s1)].iloc[0]
        rows.append(f"| {p} | {r0.minutes:g} | {r0.goals_plus_assists:g} | {r1.minutes:g} | {r1.goals_plus_assists:g} |")
        change[p] = r1.goals_plus_assists / r1.minutes * 90 - r0.goals_plus_assists / r0.minutes * 90
    table = "\n".join([f"| Player | Minutes {s0} | Goals plus assists {s0} | Minutes {s1} | Goals plus assists {s1} |",
                       "|---|---|---|---|---|"] + rows)
    q = (f"Which player had the larger increase in goals plus assists per 90 minutes from {s0} to {s1}? "
         "(Stats are for all competitions.) Answer with the player's name only.")
    return table, q, max(change, key=change.get), change
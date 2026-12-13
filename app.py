"""
Side-by-side demo: one question, up to three models.

Run:
  pip install streamlit
  streamlit run app.py

Uses exactly the same code as the evaluation (core.py, football_scoring.py), so what you see
here is what the experiments measured. Models are loaded one at a time and freed afterwards,
so three 3B models fit on a 24 GB Mac.
"""

import json
import random
import time

import streamlit as st
from datasets import load_dataset

import core
import football_scoring as fs
import scout

LABEL = {"base": "Base (Qwen2.5-3B-Instruct)", "grpo": "vishal's GRPO", "ours": "GG's GRPO"}

st.set_page_config(page_title="Small models for a football club", layout="wide")
st.title("Can a small model reason like a club analyst?")
st.caption("Qwen2.5-3B-Instruct vs vishal's GRPO checkpoint vs GG's GRPO (our own GRPO training "
           "on football questions). Greedy decoding: the same question always gives the same answer.")


@st.cache_data
def football_questions():
    return [json.loads(l) for l in open("football/questions.jsonl")]


@st.cache_data
def scout_data():
    return scout.load()


@st.cache_data
def gsm8k():
    ds = load_dataset("openai/gsm8k", "main", split="test")
    return [{"question": r["question"], "answer": r["answer"].split("####")[-1].strip()} for r in ds]


# ---------------------------------------------------------------- inputs
with st.sidebar:
    st.header("1. Choose models")
    chosen = [m for m in LABEL if st.checkbox(LABEL[m], value=True)]
    st.header("2. Choose a question")
    source = st.radio("Source", ["Football test question", "GSM8K math question", "Type your own",
                                 "Chat with the data (scouting)", "Compare players over seasons"])

q, kind, system_prompt, reference = None, None, None, None
if source == "Football test question":
    fq = football_questions()
    ids = [x["id"] for x in fq]
    pick = st.selectbox("Question (48 unseen test questions, 6 types)", ids, index=ids.index("trend_3"))
    item = fq[ids.index(pick)]
    q, kind, reference, system_prompt = item["prompt"], "football", item, fs.SYSTEM_PROMPT
    st.markdown(item["table"])
    st.markdown(f"**{item['question']}**")
elif source == "GSM8K math question":
    g = gsm8k()
    idx = st.number_input("GSM8K test index (0-1318)", 0, 1318, 2)
    q, kind, reference, system_prompt = g[idx]["question"], "gsm8k", g[idx]["answer"], core.SYSTEM_PROMPT
    st.markdown(f"**{q}**")
elif source.startswith("Chat with the data"):
    st.markdown("Ask in plain English. **Step 1** the model turns your question into filters, **step 2** code "
                "searches our player database (5 seasons, Big 5 leagues), **step 3** the models reason over the "
                "short list. Our data has no market values or fees.")
    df = scout_data()
    avail = scout.seasons(df)
    ask = st.text_area("Your scouting question", height=80, value=(
        "I want to buy a new striker who has scored 20+ goals in all competitions "
        "yet his market value is below 50mil"))
    parser = st.selectbox("Model that reads the question (step 1)", list(LABEL), format_func=LABEL.get)
    if st.button("Step 1-2: understand and search"):
        with st.spinner(f"{LABEL[parser]} is reading the question..."):
            device = core.pick_device()
            core.GEN_SETTINGS = {**core.GEN_SETTINGS, "max_new_tokens": 200}
            model, tok, _ = core.load_model(parser, device)
            raw = core.generate_one(model, tok, ask, device, system_prompt=scout.PARSE_SYSTEM)["response"]
            core.free_model(model, device)
        f, notes, src = scout.parse_question(ask, avail, raw)
        st.session_state["scout"] = {"raw": raw, "filters": f, "notes": notes, "src": src}
    state = st.session_state.get("scout")
    if state:
        with st.expander("What the model wrote (step 1)"):
            st.code(state["raw"], language="json")
        st.caption("Filters used " + ("(from the model's JSON, checked by code)" if state["src"] == "model"
                                     else "(the model's JSON was unusable, so simple rules read the question)")
                   + ". You can edit them and the search reruns.")
        text = st.text_area("Filters", json.dumps(state["filters"], indent=1), height=280)
        try:
            f, edit_notes = scout.clean_filters(json.loads(text), avail, ask)
        except json.JSONDecodeError:
            st.error("The filters are not valid JSON.")
            st.stop()
        found, search_notes = scout.search(df, f)
        for n in dict.fromkeys(state["notes"] + edit_notes + search_notes):
            st.info(n)
        if found.empty:
            st.warning("No players match. Loosen a filter above.")
            st.stop()
        multi = found["season"].nunique() > 1
        found = found.assign(player_label=found["player"] + (" (" + found["season"] + ")" if multi else ""))
        st.dataframe(found[[c for c in scout.SHOW if c in found] + ["goals_per90", "ga_per90"]],
                     hide_index=True, width="stretch")
        follow = st.selectbox("Step 3: ask the models about this short list", list(scout.FOLLOW_UPS))
        table = scout.to_markdown(found.rename(columns={"player": "_p", "player_label": "player"}),
                                  ["player", "age", "minutes", "goals", "assists", "xg"])
        q = table + "\n\n" + scout.FOLLOW_UPS[follow][0]
        answer = scout.expected_answer(found, follow)
        kind, system_prompt = "football", fs.SYSTEM_PROMPT
        reference = {"answer": answer, "kind": "name", "rows": list(found["player_label"])}
        st.markdown("**The models will see:**")
        st.markdown(table)
        st.markdown(f"**{scout.FOLLOW_UPS[follow][0]}**")
elif source == "Compare players over seasons":
    import altair as alt
    df = scout_data()
    ask = st.text_input("Who do you want to compare?",
                        "track oyarzabal's last 5 seasons goals + assists and give a graph comparing it to isak")
    all_names = sorted(df["player"].unique())
    guess = scout.find_players(ask, df)
    st.caption("Players found by code in your text (tolerates small spelling slips). Change them if needed.")
    picked = st.multiselect("Players", all_names, default=guess[:4], max_selections=4)
    if not picked:
        st.stop()
    h = scout.history(df, picked)
    metric = st.radio("Show", ["goals_plus_assists", "ga_per90", "goals", "goals_per90", "assists"], horizontal=True,
                      format_func=lambda m: {"goals_plus_assists": "Goals + assists", "ga_per90": "Goals + assists per 90",
                                             "goals": "Goals", "goals_per90": "Goals per 90", "assists": "Assists"}[m])
    st.altair_chart(
        alt.Chart(h).mark_line(point=True).encode(
            x=alt.X("season:O", title="Season", sort=scout.seasons(df)),
            y=alt.Y(f"{metric}:Q", title=metric.replace("_", " ")),
            color=alt.Color("player:N", title="Player"),
            tooltip=["player", "season", "club", "competitions", "minutes", "goals", "assists", metric]),
        width="stretch")
    for p in picked:
        have = set(h[h.player == p].season)
        gaps = [x for x in scout.seasons(df) if x not in have]
        if gaps:
            st.caption(f"{p}: no data for {', '.join(gaps)}. Possible reasons: playing outside the Big 5 leagues, "
                       "under 1 minute played, or a Manchester City / Manchester United season (those club files "
                       "were excluded from 2018-19 to 2022-23 because they overwrote each other in the download).")
    st.info("Our data has no 2023-24 season. 2018-19 to 2022-23 count all competitions; 2024-25 counts the "
            "league only, so its totals are lower by design. Per-90 numbers compare more fairly.")
    st.dataframe(h, hide_index=True, width="stretch")
    if len(picked) >= 2:
        tq = scout.trend_question(h, picked[0], picked[1])
        if tq:
            table, tq_text, answer, change = tq
            st.markdown("**Step 3: ask the models** (the same question type GG's GRPO was trained on)")
            st.markdown(table)
            st.markdown(f"**{tq_text}**")
            q, kind, system_prompt = table + "\n\n" + tq_text, "football", fs.SYSTEM_PROMPT
            reference = {"answer": answer, "kind": "name", "rows": [picked[0], picked[1]]}
        else:
            st.caption("These players do not share two seasons from 2018-19 to 2022-23, so there is no step 3.")
else:
    mode = st.radio("Prompt style", ["Football analyst", "Math"], horizontal=True)
    q = st.text_area("Your question (paste a small stats table above it for football)", height=180,
                     value="| Player | Minutes | Goals |\n|---|---|---|\n| A | 1800 | 9 |\n| B | 2700 | 12 |\n"
                           "| C | 900 | 6 |\n\nWhich player scores the most goals per 90 minutes? "
                           "Answer with the player's name only.")
    kind = "custom"
    system_prompt = fs.SYSTEM_PROMPT if mode == "Football analyst" else core.SYSTEM_PROMPT

if reference is not None:
    ref_text = reference["answer"] if kind == "football" else reference
    st.caption(f"Reference answer (hidden from the models): {ref_text}")

run = st.button("Ask the models", type="primary", disabled=not chosen or not q)

# Same token limits as the experiments: 512 for GSM8K (run_eval.py), 1,024 for football (run_football.py)
max_new = 512 if kind == "gsm8k" else 1024
core.GEN_SETTINGS = {**core.GEN_SETTINGS, "max_new_tokens": max_new}

# ---------------------------------------------------------------- how it works
with st.expander("How the model turns this question into an answer (input → output)"):
    st.markdown(
        "1. **Prompt:** a system message (the instructions) + your question.\n"
        "2. **Chat template:** Qwen's template wraps them in special tokens (shown below).\n"
        "3. **Tokenizer:** the text becomes token IDs (about 0.75 words per token).\n"
        "4. **Model:** a 36-layer decoder-only transformer predicts the next token, one at a time. "
        f"Greedy decoding always takes the most likely token, up to {max_new:,} new tokens.\n"
        "5. **Decode:** the new tokens become text (the model's working).\n"
        "6. **Answer extraction:** the text after the last \"Final answer:\" is compared with the reference.\n"
        "7. **GG's GRPO** is the same base model plus a LoRA adapter (1.9% extra weights) trained with GRPO.")
    st.code(f"SYSTEM: {system_prompt}\n\nUSER: {q or ''}", language="text")

# ---------------------------------------------------------------- run
if run:
    device = core.pick_device()
    cols = st.columns(len(chosen))
    for col, name in zip(cols, chosen):
        with col:
            st.subheader(LABEL[name])
            with st.spinner(f"Loading {LABEL[name]} and generating..."):
                model, tok, load_s = core.load_model(name, device)
                template = tok.apply_chat_template(
                    [{"role": "system", "content": system_prompt}, {"role": "user", "content": q}],
                    add_generation_prompt=True, tokenize=False)
                n_prompt = len(tok(template)["input_ids"])
                r = core.generate_one(model, tok, q, device, system_prompt=system_prompt)
                core.free_model(model, device)

            if kind == "football":
                s = fs.score(r["response"], reference)
                verdict = "✅ correct" if s["correct_strict"] else ("⚠️ right answer, format missing"
                                                                 if s["correct_lenient"] else "❌ wrong")
                st.markdown(f"**Answer:** {s['answer_text']}  \n**{verdict}**")
            elif kind == "gsm8k":
                s = core.score(r["response"], core.to_number(reference))
                verdict = "✅ correct" if s["correct_strict"] else ("⚠️ right number, format missing"
                                                                 if s["correct_lenient"] else "❌ wrong")
                st.markdown(f"**Answer:** {s['predicted_answer']}  \n**{verdict}**")
            else:
                text, method = fs.final_text(r["response"])
                st.markdown(f"**Answer:** {text}")

            st.caption(f"{n_prompt} prompt tokens → {r['new_tokens']} new tokens · "
                       f"{r['gen_seconds']} s · {r['tokens_per_second']} tokens/s"
                       f"{f' · hit the {max_new:,}-token limit' if r['hit_token_limit'] else ''}")
            with st.expander("Full working"):
                st.text(r["response"])
            with st.expander("Exact text the model received (chat template)"):
                st.code(template, language="text")
"""WM-Concord, the simple demo: one Othello game, one Manhattan route, and how each diagnostic looks at them.

Built for the final presentation (December 8, 2026). It runs from the repo alone: the Othello rules
(src/domains/othello.py), the committed street map (src/domains/maps_edges.csv, maps_coordinates.csv) and the
committed results (results/). No data download, no checkpoint and no GPU are needed, and it never writes a file.

What it shows
    Othello      one game of random legal moves (seed 7), move by move: the board, the moves the model sees,
                 the legal next moves. Below it, each diagnostic on that game, with the real scores of the zoo
                 model you pick.
    Navigation   one route on the Manhattan map (a shortest route, as in the training data), step by step: the
                 car, the destination, the legal turns. Below it, each diagnostic on that route, with the real
                 scores of the zoo model you pick.
    Agreement    the headline: Kendall W of the four diagnostics, raw and with competence controlled, against
                 the chance level 0.25, on both domains.

Run from the repo root:
    streamlit run demo/simple_app.py
"""

from __future__ import annotations

import functools
import importlib.util
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import networkx as nx
import numpy as np
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


oth = _load("othello", "src/domains/othello.py")
maps = _load("maps", "src/domains/maps.py")

INK, MUTED, NAVY, RED, GREEN, GOLD = "#14324A", "#5B6670", "#2A6FA8", "#C8432F", "#1E7F4F", "#D9A400"
COLS = "ABCDEFGH"
D3_SQUARES = ("C4", "F5", "C3", "F6")      # the four D3 questions on Othello (src/diagnostics/d3/inductive_bias.py)
H_TURNS, R_METRES = 10, 823.9               # navigation D3 thresholds (results/prereg/maps_amendment5_numbers.json)


def sq_name(s: int) -> str:
    return COLS[s % 8] + str(s // 8 + 1)


def sq_of(name: str) -> int:
    return (int(name[1]) - 1) * 8 + COLS.index(name[0])


def read_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


# ==========================================================================
# Othello: the game, the pairs, the drawing
# ==========================================================================

@functools.lru_cache(maxsize=1)
def othello_game():
    moves = oth.play_random_game(np.random.default_rng(7))
    moves = [int(m) for m in moves if m >= 0]
    boards, movers = oth.replay(np.array(moves))
    return moves, boards, movers


def board_after(k: int, moves, boards, movers):
    """Board after k moves, who moved last, and the legal next moves."""
    if k == 0:
        b = oth.start_board()
        return b, None, oth.legal_moves(b, oth.BLACK)
    b, mover = boards[k - 1], int(movers[k - 1])
    return b, mover, oth.legal_next(b, mover)


@functools.lru_cache(maxsize=1)
def same_board_pair():
    """Two different 4 move openings that reach the same board (the kind of pair D2 compares)."""
    seen: dict[bytes, list[int]] = {}

    def walk(board, player, seq):
        if len(seq) == 4:
            key = board.tobytes() + bytes([player])
            if key in seen and seen[key] != seq:
                return seen[key], seq
            seen.setdefault(key, seq)
            return None
        for s in oth.legal_moves(board, player):
            b = board.copy()
            b[oth.flips_for(b, s, player)] = player
            b[s] = player
            found = walk(b, oth.other(player), seq + [s])
            if found:
                return found
        return None

    return walk(oth.start_board(), oth.BLACK, [])


def draw_board(board, *, last=None, legal=(), ring=(), title=None, size=3.6):
    fig, ax = plt.subplots(figsize=(size, size))
    ax.set_facecolor("#2E7D4F")
    for i in range(9):
        ax.plot([i, i], [0, 8], color="#1F5E3A", lw=1)
        ax.plot([0, 8], [i, i], color="#1F5E3A", lw=1)
    for s in range(64):
        r, c = divmod(s, 8)
        x, y = c + 0.5, 7.5 - r
        if board[s]:
            face = "#111111" if board[s] == oth.BLACK else "#F5F5F5"
            ax.add_patch(plt.Circle((x, y), 0.4, color=face, ec="#111111", lw=1))
        elif s in legal:
            ax.add_patch(plt.Circle((x, y), 0.12, color=GOLD))
        if s == last:
            ax.add_patch(plt.Rectangle((c, 7 - r), 1, 1, fill=False, ec=RED, lw=3))
        if s in ring:
            ax.add_patch(plt.Rectangle((c + 0.05, 7.05 - r), 0.9, 0.9, fill=False, ec="#4FC3F7", lw=3))
    ax.set_xticks(np.arange(8) + 0.5, list(COLS))
    ax.set_yticks(np.arange(8) + 0.5, [str(8 - i) for i in range(8)])
    ax.tick_params(length=0, labelsize=9)
    ax.set_xlim(0, 8)
    ax.set_ylim(0, 8)
    ax.set_aspect("equal")
    if title:
        ax.set_title(title, fontsize=10, color=INK)
    fig.tight_layout()
    return fig


# ==========================================================================
# Navigation: the graph, one route, the drawing
# ==========================================================================

@functools.lru_cache(maxsize=1)
def street_graph():
    lat, lon = maps.coordinates()
    g = nx.DiGraph()
    for u in range(1, maps.N_NODES + 1):
        for i, t in enumerate(maps.TURNS):
            v = int(maps.NEXT[u, i])
            if v >= 0:
                g.add_edge(u, v, turn=t, w=metres(lat[u], lon[u], lat[v], lon[v]))
    return g


def metres(la1, lo1, la2, lo2) -> float:
    p1, p2 = math.radians(la1), math.radians(la2)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lo2 - lo1) / 2) ** 2
    return 2 * 6_371_008.8 * math.asin(math.sqrt(a))


@functools.lru_cache(maxsize=1)
def nav_route():
    """One shortest route of 14 to 22 turns (fixed seed), plus a second route that reaches one of its
    intersections from another start with the same destination (a D2 same state pair)."""
    g = street_graph()
    rng = np.random.default_rng(11)
    nodes = sorted(g.nodes)
    s = int(rng.choice(nodes))
    paths = nx.single_source_dijkstra_path(g, s, weight="w")
    ends = sorted(d for d, p in paths.items() if 14 <= len(p) - 1 <= 22)
    path = paths[int(rng.choice(ends))]
    mid = path[len(path) // 2]
    into_mid = nx.single_source_dijkstra_path(g.reverse(copy=False), mid, weight="w")   # reversed paths to mid
    starts = sorted(u for u, p in into_mid.items() if 6 <= len(p) - 1 <= 12 and not set(p[1:]) & set(path))
    p2 = into_mid[int(rng.choice(starts))][::-1]
    return path, p2 + path[len(path) // 2 + 1:], mid


def turns_of(path) -> list[str]:
    g = street_graph()
    return [g[u][v]["turn"] for u, v in zip(path, path[1:])]


@functools.lru_cache(maxsize=1)
def turn_dist_from(dest: int) -> dict[int, int]:
    """Fewest turns from every intersection to `dest`."""
    return nx.single_source_shortest_path_length(street_graph().reverse(copy=False), dest)


@functools.lru_cache(maxsize=1)
def street_segments() -> np.ndarray:
    lat, lon = maps.coordinates()
    src, nxt = np.nonzero(maps.NEXT[1:] >= 0)
    a, b = src + 1, maps.NEXT[1:][src, nxt]
    return np.stack([np.c_[lon[a], lat[a]], np.c_[lon[b], lat[b]]], axis=1)


def draw_map(routes, *, car=None, dest=None, ghost=None, car_label="the car now", title=None, size=(6.2, 6.2)):
    """routes: list of (path, colour, label), drawn in order. ghost: a path drawn faint and dashed under them
    (the planned route). The view is fitted to every path shown."""
    lat, lon = maps.coordinates()
    fig, ax = plt.subplots(figsize=size)
    ax.add_collection(LineCollection(street_segments(), colors="#C9C9C2", linewidths=0.5, zorder=1))
    pts = list(ghost) if ghost else []
    if ghost:
        ax.plot(lon[ghost], lat[ghost], color=NAVY, lw=2.5, ls="--", alpha=0.9, zorder=4, label="planned route")
    for path, col, lab in routes:
        ax.plot(lon[path], lat[path], color=col, lw=3, zorder=3, label=lab)
        ax.scatter(lon[path[0]], lat[path[0]], s=60, color=col, zorder=4, marker="o")
        pts += list(path)
    if dest is not None:
        ax.scatter(lon[dest], lat[dest], s=220, marker="*", color=GOLD, ec=INK, zorder=5, label="destination")
    if car is not None:
        ax.scatter(lon[car], lat[car], s=140, color=RED, ec="white", lw=1.5, zorder=6, label=car_label)
    la, lo = lat[pts], lon[pts]
    pad = 0.004
    extent = (lo.min() - pad, lo.max() + pad, la.min() - pad, la.max() + pad)
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_aspect(1 / math.cos(math.radians(40.76)))
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color("#DDDDD5")
    ax.legend(loc="lower right", fontsize=8, frameon=True)
    if title:
        ax.set_title(title, fontsize=10, color=INK)
    fig.tight_layout()
    return fig


# ==========================================================================
# Results of one zoo model
# ==========================================================================

def zoo_ids(domain: str) -> list[str]:
    ids = sorted(p.stem for p in (RESULTS / "D1_next_token").glob(f"{domain}_*.json"))
    return [i for i in ids if "_gpt_" not in i and "_vafa_" not in i and not i.endswith("_s100")]


def scores(model_id: str, domain: str) -> dict:
    out = {d: read_json(RESULTS / folder / f"{model_id}.json") for d, folder in
           [("D1", "D1_next_token"), ("D2", "D2_state_equiv"), ("D3", "D3_inductive_bias"), ("D4", "D4_probing")]}
    out["F"] = read_json(RESULTS / ("fragility_v2" if domain == "othello" else "fragility_maps") / f"{model_id}.json")
    return out


def ok(r: dict | None) -> bool:
    return bool(r) and r.get("status", "ok") == "ok" and r.get("score") is not None


def layer_chart(d4: dict, domain: str):
    det = d4["details"]
    n = len(det["probe_acc_by_layer"])
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    x = np.arange(n)
    ax.plot(x, det["probe_acc_by_layer"], color=NAVY, lw=2, marker="o", ms=4, label="probe reads the true state")
    ax.plot(x, det["control_acc_by_layer"], color=MUTED, lw=2, ls="--", label="control task (random labels)")
    if domain == "othello" and "occupancy_baseline_acc" in det:
        ax.axhline(det["occupancy_baseline_acc"], color=RED, lw=1.5, ls=":", label="baseline: only which squares are filled")
    best = det["best_layer"]
    ax.scatter([best], [det["probe_acc_by_layer"][best]], s=90, facecolor="none", ec=INK, lw=2, zorder=5)
    ax.set_xlabel("layer (0 = embedding)", fontsize=9)
    ax.set_ylabel("accuracy", fontsize=9)
    ax.set_ylim(0, 1)
    ax.grid(axis="y", color="#E2E0D8")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    fig.tight_layout()
    return fig


def model_picker(domain: str, default: str, key: str) -> tuple[str, dict]:
    ids = zoo_ids(domain)
    mid = st.selectbox("Zoo model whose real scores are shown below", ids, index=ids.index(default), key=key,
                       help="All 81 zoo models of this domain. Scores are read from results/.")
    return mid, scores(mid, domain)


# ==========================================================================
# Page
# ==========================================================================

st.set_page_config(page_title="WM-Concord demo", layout="wide")
st.title("Do world model diagnostics agree?")
st.markdown(
    "A model reads **only a list of moves** and predicts the next one. It never sees the board or the map. "
    "Four kinds of tests (D1 to D4) claim to tell whether it has built an inner picture of the world, a "
    "**world model**. Here is one Othello game and one Manhattan route, and what each test looks at."
)
tab_o, tab_n, tab_a = st.tabs(["Othello: one game", "Navigation: one route", "Do the tests agree?"])

# --------------------------------------------------------------------------
with tab_o:
    moves, boards, movers = othello_game()
    k = st.slider("Move", 0, len(moves), 20, key="o_move",
                  help="How many moves of the game have been played. Black moves first.")
    board, mover, legal = board_after(k, moves, boards, movers)
    left, right = st.columns([1, 1.3])
    with left:
        st.pyplot(draw_board(board, last=moves[k - 1] if k else None, legal=set(legal)), clear_figure=True)
        st.caption("Red square: the last move. Gold dots: every legal next move.")
    with right:
        st.markdown("**What the model sees** (the moves so far, nothing else):")
        st.code(" ".join(sq_name(m) for m in moves[:k]) or "(start of the game)", language=None)
        nxt = sq_name(moves[k]) if k < len(moves) else "game over"
        st.markdown(f"**What it must do:** predict the next move. The game continued with **{nxt}**.")
        st.markdown(f"**Legal next moves here ({len(legal)}):** " + (", ".join(sq_name(s) for s in legal) or "none"))
        n_black, n_white = int((board == oth.BLACK).sum()), int((board == oth.WHITE).sum())
        st.markdown(f"Discs: black {n_black}, white {n_white}. To know which moves are legal, the model has to "
                    "work out where every disc is and which colour it is, from the move list alone.")

    st.divider()
    mid, sc = model_picker("othello", "othello_transformer_large_synthetic_s0", "o_model")
    st.markdown("#### How each diagnostic looks at this game")

    with st.expander("D1 · Next token validity: is its top guess legal?", expanded=True):
        st.markdown(f"At this position the model's top guess counts as valid if it is one of the "
                    f"**{len(legal)} gold squares**. D1 is the share of positions, over 1,000 test games, where it is.")
        if ok(sc["D1"]):
            st.metric(f"D1 of {mid}", f"{sc['D1']['score']:.3f}")
        st.info("D1 is almost the same number as plain skill (the legal move rate): Kendall tau 0.968 on Othello. "
                "So D1 alone cannot tell skill from understanding.")

    with st.expander("D2 · State equivalence: same board, same behaviour?"):
        pair = same_board_pair()
        c1, c2, c3 = st.columns([1, 1, 1.4])
        if pair:
            def play(seq):
                bd, p = oth.start_board(), oth.BLACK
                for s in seq:
                    bd[oth.flips_for(bd, s, p)] = p
                    bd[s] = p
                    p = oth.other(p)
                return bd, p
            (b1, p1), (b2, _) = play(pair[0]), play(pair[1])
            lg = set(oth.legal_moves(b1, p1))
            with c1:
                st.pyplot(draw_board(b1, legal=lg, title="Order 1: " + " ".join(sq_name(s) for s in pair[0]), size=3.0),
                          clear_figure=True)
            with c2:
                st.pyplot(draw_board(b2, legal=lg, title="Order 2: " + " ".join(sq_name(s) for s in pair[1]), size=3.0),
                          clear_figure=True)
        with c3:
            st.markdown("Two **different move lists** can lead to the **same board**. A model that tracks the board "
                        "should then allow the same next moves after both (here the same gold squares). "
                        "And two different boards should get different next moves.")
            st.markdown("D2 counts both kinds of mistakes (after Vafa et al. 2024): **compression error** "
                        "(same board, different behaviour) and **distinction error** (different boards, same "
                        "behaviour). D2 = 1 − the mean of the two.")
            if ok(sc["D2"]):
                d = sc["D2"]["details"]
                st.metric(f"D2 of {mid}", f"{sc['D2']['score']:.3f}")
                st.caption(f"compression error {d['compression_error']:.3f}, distinction error {d['distinction_error']:.3f}")

    with st.expander("D3 · Inductive bias: does training help it learn new board questions?"):
        mover_now = mover if mover is not None else oth.WHITE
        rows = []
        for name in D3_SQUARES:
            v = int(board[sq_of(name)])
            ans = "empty" if v == 0 else ("yes" if v == mover_now else "no")
            rows.append({"question": f"Is {name} mine? (mine = the player who just moved)", "answer on this board": ans})
        c1, c2 = st.columns([1, 1.4])
        with c1:
            st.pyplot(draw_board(board, ring={sq_of(n) for n in D3_SQUARES}, title="The four D3 squares (blue)", size=3.0),
                      clear_figure=True)
        with c2:
            st.table(rows)
            st.markdown("The model was never trained on these questions. D3 teaches them to a copy of the trained "
                        "model and to a copy with **random weights**, from only 64 examples each, and compares. If "
                        "training built a board inside the model, the trained copy should learn them faster "
                        "(after Vafa et al. 2025).")
            if ok(sc["D3"]):
                d = sc["D3"]["details"]
                st.metric(f"D3 of {mid} (trained minus random)", f"{sc['D3']['score']:.3f}")
                st.caption(f"balanced accuracy: trained {d['pretrained_balanced_accuracy']:.3f}, "
                           f"random weights {d['random_balanced_accuracy']:.3f}")

    with st.expander("D4 · Representation probing: can we read the board from inside the model?"):
        c1, c2 = st.columns([1.2, 1])
        with c1:
            if ok(sc["D4"]):
                st.pyplot(layer_chart(sc["D4"], "othello"), clear_figure=True)
        with c2:
            st.markdown("A small classifier (a **probe**) reads the model's activations at each layer and tries to "
                        "say, for every square, mine, theirs or empty, on the board shown above. A **control task** "
                        "with made up labels checks that the probe is not just memorising.")
            st.markdown("D4 = probe accuracy minus control accuracy at the best layer (circled), and a causal "
                        "check: editing one square inside the model should change its next move.")
            if ok(sc["D4"]):
                st.metric(f"D4 of {mid} (selectivity)", f"{sc['D4']['score']:.3f}")
            st.caption("Limit: on 16 of 81 Othello models (all LSTMs) the probe does no better than knowing only "
                       "which squares are filled (red dotted line).")

    with st.expander("Fragility: does it break on shifted games? (the outcome for H3)"):
        c1, c2 = st.columns([1, 1.4])
        with c1:
            st.pyplot(draw_board(board.reshape(8, 8).T.ravel(), title="The same board, transposed", size=3.0),
                      clear_figure=True)
        with c2:
            st.markdown("Fragility tests the model on games it was not trained on: other kinds of games, the board "
                        "flipped or rotated (the rules do not change), positions after a pass, and **detours** where "
                        "some moves are replaced by random or unlikely ones. Each is a drop in the legal move rate.")
            f = sc["F"]
            if f:
                rel = f["fragility"] / f["in_distribution_legal_rate"]
                st.metric(f"Relative fragility of {mid} (higher breaks more)", f"{rel:.3f}")
                st.caption(f"mean drop {f['fragility']:.3f} over 9 shifts, legal rate in distribution "
                           f"{f['in_distribution_legal_rate']:.3f}")
            st.markdown("H3 asks: which of D1 to D4 best predicts this number?")

# --------------------------------------------------------------------------
with tab_n:
    path, path2, mid_node = nav_route()
    turns = turns_of(path)
    dest = path[-1]
    lat, lon = maps.coordinates()
    step = st.slider("Step", 0, len(turns), 6, key="n_step", help="How many turns of the route the car has driven.")
    car = path[step]
    left, right = st.columns([1.3, 1])
    with left:
        st.pyplot(draw_map([(path[: step + 1], NAVY, "driven so far")], car=car, dest=dest, ghost=path,
                           title="Manhattan: one shortest route"), clear_figure=True)
        st.caption("Grey: every street of the map (4,579 intersections). The model never sees this picture.")
    with right:
        st.markdown("**What the model sees** (the route so far as tokens):")
        st.code(f"start {maps.node_of_token(path[0])}  destination {maps.node_of_token(dest)}  "
                + " ".join(turns[:step]), language=None)
        legal_n = [maps.token_name(t) for t in maps.legal_next(car, dest)]
        nxt = turns[step] if step < len(turns) else "end"
        st.markdown(f"**What it must do:** predict the next turn. The route continues with **{nxt}**.")
        st.markdown(f"**Legal next tokens here ({len(legal_n)}):** {', '.join(legal_n) or 'none'}")
        st.markdown("Only some of the 8 directions exist at each intersection, and `end` is legal only at the "
                    "destination. To know which, the model has to track where the car is from the turns alone.")

    st.divider()
    mid_n, scn = model_picker("maps", "maps_mamba_large_shortest_paths_s0", "n_model")
    st.markdown("#### How each diagnostic looks at this route")

    with st.expander("D1 · Next token validity: is its top guess a legal turn?", expanded=True):
        st.markdown(f"Here the top guess counts as valid if it is one of: **{', '.join(legal_n)}**. "
                    "D1 is the share of positions, over 1,000 test routes, where it is.")
        if ok(scn["D1"]):
            st.metric(f"D1 of {mid_n}", f"{scn['D1']['score']:.3f}")
        st.info("As on Othello, D1 is almost plain skill: Kendall tau 0.971 with the legal move rate.")

    with st.expander("D2 · State equivalence: same intersection, same behaviour?"):
        c1, c2 = st.columns([1.3, 1])
        with c1:
            st.pyplot(draw_map([(path[: len(path) // 2 + 1], NAVY, "route 1"),
                                (path2[: path2.index(mid_node) + 1], RED, "route 2")],
                               car=mid_node, dest=dest, car_label="the same intersection",
                               title="Two routes reach the same intersection"),
                      clear_figure=True)
        with c2:
            st.markdown("Two routes from **different starts** reach the **same intersection** with the **same "
                        "destination**. From here on, the legal turns are the same, so a model that tracks the car "
                        "should behave the same after both.")
            st.markdown("D2 counts the mistakes: different behaviour for the same state (compression error), and "
                        "the same behaviour for different states (distinction error). D2 = 1 − their mean.")
            if ok(scn["D2"]):
                d = scn["D2"]["details"]
                st.metric(f"D2 of {mid_n}", f"{scn['D2']['score']:.3f}")
                st.caption(f"compression error {d['compression_error']:.3f}, distinction error {d['distinction_error']:.3f}")

    with st.expander("D3 · Inductive bias: does training help it learn new map questions?"):
        td = turn_dist_from(dest).get(car, -1)
        dist_m = metres(lat[car], lon[car], lat[dest], lon[dest])
        rows = [
            {"question": f"Is the destination at most {H_TURNS} turns away?", "answer here": "yes" if 0 <= td <= H_TURNS else "no",
             "why": f"{td} turns"},
            {"question": f"Is it at most {R_METRES:.0f} m away in a straight line?", "answer here": "yes" if dist_m <= R_METRES else "no",
             "why": f"{dist_m:.0f} m"},
            {"question": "Is the car east of the destination?", "answer here": "yes" if lon[car] > lon[dest] else "no",
             "why": "longitude of the car vs the destination"},
        ]
        st.table(rows)
        st.markdown("As on Othello: teach these questions, from 64 examples, to the trained model and to a copy "
                    "with random weights. If training built a map inside the model, the trained copy learns faster.")
        if ok(scn["D3"]):
            d = scn["D3"]["details"]
            st.metric(f"D3 of {mid_n} (trained minus random)", f"{scn['D3']['score']:.3f}")
            st.caption(f"balanced accuracy: trained {d['pretrained_balanced_accuracy']:.3f}, "
                       f"random weights {d['random_balanced_accuracy']:.3f}")

    with st.expander("D4 · Representation probing: can we read the car's position from inside the model?"):
        c1, c2 = st.columns([1.2, 1])
        with c1:
            if ok(scn["D4"]):
                st.pyplot(layer_chart(scn["D4"], "maps"), clear_figure=True)
        with c2:
            st.markdown(f"The probe tries to name the **current intersection** (one of {maps.N_NODES:,}) from the "
                        "activations at each layer, against a control task with made up labels. D4 = probe minus "
                        "control at the best layer (circled), plus the causal check.")
            if ok(scn["D4"]):
                st.metric(f"D4 of {mid_n}", f"{scn['D4']['score']:.3f}")
            st.caption("On navigation, all 27 transformers get a negative D4 (the control task beats the probe), "
                       "which drives the architecture effect in H2.")

    with st.expander("Fragility: does it break on detours? (the outcome for H3)"):
        g = street_graph()
        options = [v for v in g.successors(car) if v != path[step + 1]] if step < len(turns) else []
        c1, c2 = st.columns([1.3, 1])
        with c1:
            if options:
                # the detour turn whose way back differs most from the planned route
                backs = [nx.shortest_path(g, v, dest, weight="w") for v in sorted(options)
                         if nx.has_path(g, v, dest)]
                back = max(backs, key=lambda p: len(set(p) - set(path))) if backs else []
            if options and back:
                st.pyplot(draw_map([(path[: step + 1] + back, RED, "with a detour here")], ghost=path, car=car,
                                   dest=dest, title="A detour, then back to the destination"), clear_figure=True)
            else:
                st.caption("Move the step slider back from the end to see a detour.")
        with c2:
            st.markdown("The model drives itself. Now and then its move is replaced by a random or unlikely legal "
                        "turn (a **detour**), so it lands on routes it never saw. Other shifts: routes of another "
                        "distribution, and rarely visited intersections. Each is a drop in the legal move rate.")
            f = scn["F"]
            if f:
                st.metric(f"Relative fragility of {mid_n} (higher breaks more)", f"{f['relative_fragility']:.3f}")
            st.markdown("H3 asks: which of D1 to D4 best predicts this number?")

# --------------------------------------------------------------------------
with tab_a:
    st.markdown("For each domain, Kendall's **W** measures how much the four diagnostics rank the models the same "
                "way: 1 is perfect agreement, and **0.25 is chance** for four rankings. *Skill removed* = each "
                "ranking with the model's legal move rate (competence) taken out first.")
    data = {}
    for d in ("othello", "maps"):
        h = read_json(RESULTS / "analysis" / d / "summary.json")["H1"]
        data[d] = [(h["kendall_w"], *h["kendall_w_ci"]), (h["kendall_w_residual"], *h["kendall_w_residual_ci"])]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    w = 0.36
    for j, (d, col, lab) in enumerate([("othello", NAVY, "Othello"), ("maps", RED, "Navigation")]):
        for i, (v, lo, hi) in enumerate(data[d]):
            x = i + (j - 0.5) * (w + 0.03)
            ax.bar(x, v, w, color=col, label=lab if i == 0 else None, zorder=2)
            ax.errorbar(x, v, yerr=[[v - lo], [hi - v]], color=INK, capsize=5, lw=1.2, zorder=3)
            ax.text(x, v / 2, f"{v:.2f}", ha="center", va="center", color="white", fontsize=11, weight="bold", zorder=4)
    ax.axhline(0.25, color=MUTED, ls="--", lw=1.5, zorder=1)
    ax.text(1.85, 0.265, "chance", color=MUTED, fontsize=9, ha="right")
    ax.set_xlim(-0.55, 1.9)
    ax.set_ylim(0, 1)
    ax.set_xticks([0, 1], ["Raw scores", "Skill removed"])
    ax.set_ylabel("Kendall W of D1 to D4")
    ax.grid(axis="y", color="#E2E0D8", zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    c1, c2 = st.columns([1.4, 1])
    with c1:
        st.pyplot(fig, clear_figure=True)
        st.caption("Bars: W; lines: 95% configuration bootstrap intervals. From results/analysis/*/summary.json.")
    with c2:
        st.markdown("**Othello:** the tests seem to agree (0.87), but with skill removed agreement falls to "
                    "chance (0.27). They mostly measure how good the model is.")
        st.markdown("**Navigation:** they agree only weakly even on raw scores (0.54), and modestly above chance "
                    "once skill is removed (0.35).")
        st.markdown("**So:** one diagnostic is not enough. Report several, and control for skill.")

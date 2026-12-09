import warnings

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.optimize import curve_fit
from sklearn.ensemble import RandomForestRegressor

st.set_page_config(page_title="Battery Digital Twin", page_icon="🔋", layout="wide")


# ----------------------------------------------------------------------
# Σταθερές & παραδοχές
# ----------------------------------------------------------------------
NOMINAL_AH = 2.0        # ονομαστική χωρητικότητα των 18650 του NASA dataset
HORIZON = 120           # πόσους κύκλους μπροστά κοιτάει το twin
MIN_POINTS_FIT = 12     # κάτω από αυτό δεν εμπιστευόμαστε το τοπικό fit
DECISION_EVERY = 5      # το BMS ξανασκέφτεται πολιτική φόρτισης ανά 5 κύκλους
FAULT_DROP = 0.12       # απότομη πτώση χωρητικότητας όταν "χαλάει" μια κυψέλη
FAULT_R_BUMP = 1.30     # και η αντίσταση ανεβαίνει ~30%

# ΠΑΡΑΔΟΧΗ: πόσο επιβραδύνεται η φθορά όταν φορτίζουμε πιο αργά.
# Δεν βγαίνουν από το NASA dataset (έχει σταθερό C-rate). Είναι λογικές τιμές
# που ακολουθούν την τάση της βιβλιογραφίας και μπορούν να αλλάξουν εδώ.
FADE_MULT = {1.0: 1.00, 0.6: 0.80, 0.4: 0.65, 0.2: 0.45}

# υστέρηση: ξαναανεβαίνουμε σε πιο γρήγορη φόρτιση μόνο όταν το RUL έχει καθαρά βελτιωθεί
RELEASE_RUL = {0.4: 25, 0.6: 45}


# ----------------------------------------------------------------------
# Δεδομένα
# ----------------------------------------------------------------------
def _to_float(x):
    """Κάποια αρχεία έχουν τα Re/Rct ως μιγαδικά strings, π.χ. '(0.05+0j)'."""
    try:
        return float(x)
    except (TypeError, ValueError):
        try:
            return complex(str(x).replace(" ", "")).real
        except ValueError:
            return np.nan


@st.cache_data
def load_data(path="metadata.csv"):
    raw = pd.read_csv(path)
    raw["type"] = raw["type"].astype(str).str.strip().str.lower()

    have_imp = "Re" in raw.columns and "Rct" in raw.columns
    if have_imp:
        raw["Re"] = raw["Re"].map(_to_float)
        raw["Rct"] = raw["Rct"].map(_to_float)

    frames = []
    for bat_id, g in raw.groupby("battery_id"):
        g = g.reset_index(drop=True)          # η σειρά του αρχείου = χρονική σειρά
        g["cap"] = pd.to_numeric(g["Capacity"], errors="coerce")
        is_dis = (g["type"] == "discharge") & g["cap"].notna()
        g["n_dis"] = is_dis.cumsum()          # πόσες εκφορτίσεις έχουν γίνει μέχρι εδώ

        dis = g[is_dis].reset_index(drop=True).copy()
        if dis.empty:
            continue
        dis["cycle"] = np.arange(1, len(dis) + 1)
        dis["Capacity"] = dis["cap"]
        dis["soh"] = dis["Capacity"] / NOMINAL_AH * 100

        # Αντίσταση: αν έχουμε πραγματικές μετρήσεις impedance, τις χρησιμοποιούμε
        r_measured = False
        if have_imp:
            imp = g[(g["type"] == "impedance") & g["Re"].notna() & g["Rct"].notna()]
            if len(imp) >= 2:
                key = imp["n_dis"].clip(lower=1)
                r_by_cycle = ((imp["Re"] + imp["Rct"]) * 1000).groupby(key).mean()
                dis["r_mohm"] = np.interp(dis["cycle"], r_by_cycle.index.values, r_by_cycle.values)
                r_measured = True
        if not r_measured:
            # εφεδρική εκτίμηση, δεν είναι μέτρηση
            dis["r_mohm"] = 50.0 + (100.0 - dis["soh"]) * 2.4
        dis["r_measured"] = r_measured

        temp = pd.to_numeric(dis["ambient_temperature"], errors="coerce")
        dis["ambient_temperature"] = temp.fillna(temp.median() if temp.notna().any() else 24.0)

        frames.append(dis[["battery_id", "cycle", "Capacity", "ambient_temperature",
                           "soh", "r_mohm", "r_measured"]])

    return pd.concat(frames, ignore_index=True)


# ----------------------------------------------------------------------
# Μοντέλα: fleet (Random Forest) + τοπικό παραμετρικό fit
# ----------------------------------------------------------------------
@st.cache_resource
def train_fleet_model(data, active_battery):
    """Μαθαίνει από τις ΥΠΟΛΟΙΠΕΣ μπαταρίες, ώστε να μη βλέπει την ενεργή."""
    fleet = data[(data["battery_id"] != active_battery) & (data["cycle"] <= 200)]
    if len(fleet) < 50:
        fleet = data
    X = fleet[["cycle", "ambient_temperature"]].values
    y = fleet["Capacity"].values
    model = RandomForestRegressor(n_estimators=100, max_depth=6, random_state=42)
    model.fit(X, y)
    return model


def fleet_values(rf, cycles, temp):
    X = np.column_stack([cycles, np.full(len(cycles), temp)])
    return rf.predict(X)


def _dexp(k, a, b, c, d):
    return a * np.exp(b * k) + c * np.exp(d * k)


def fit_capacity_curve(k, y):
    """Διπλό εκθετικό fit στην ιστορία. Αν δεν συγκλίνει, πέφτουμε σε ευθεία."""
    k = np.asarray(k, float)
    y = np.asarray(y, float)
    if len(k) >= MIN_POINTS_FIT:
        p0 = [0.3 * y[0], -0.03, 0.7 * y[0], -0.0005]
        bounds = ([0, -0.2, 0, -0.02], [3, 0, 3, 0])
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                p, _ = curve_fit(_dexp, k, y, p0=p0, bounds=bounds, maxfev=3000)
            return lambda x, p=p: _dexp(np.asarray(x, float), *p)
        except (RuntimeError, ValueError):
            pass
    last = slice(-30, None)
    slope, icpt = np.polyfit(k[last], y[last], 1) if len(k) >= 2 else (0.0, y[-1])
    slope = min(slope, 0.0)
    return lambda x: icpt + slope * np.asarray(x, float)


def rul_from_curve(curve, eol):
    idx = np.where(curve <= eol)[0]
    return int(idx[0] + 1) if len(idx) else np.inf


def _quantile(sorted_vals, q):
    return sorted_vals[int(round(q * (len(sorted_vals) - 1)))]


def blend_weight(k, y, rf, temp):
    """Πόσο εμπιστευόμαστε το τοπικό μοντέλο έναντι του fleet; Το κρίνουμε με
    ένα μικρό backtest στους τελευταίους κύκλους της ιστορίας."""
    hold = min(10, len(y) // 4)
    if hold < 3 or len(y) - hold < MIN_POINTS_FIT:
        return 0.6
    f = fit_capacity_curve(k[:-hold], y[:-hold])
    local_err = np.mean(np.abs(f(k[-hold:]) - y[-hold:]))

    cut = k[-hold - 1]
    fl = fleet_values(rf, np.concatenate([[cut], k[-hold:]]), temp)
    fleet_pred = f(np.array([cut]))[0] + (fl[1:] - fl[0])
    fleet_err = np.mean(np.abs(fleet_pred - y[-hold:]))

    a, b = 1 / (local_err + 1e-3), 1 / (fleet_err + 1e-3)
    return float(np.clip(a / (a + b), 0.2, 0.9))


def forecast_future(k, y, temp, rf, horizon=HORIZON, eol=1.4, n_boot=15, seed=7):
    """Πρόβλεψη χωρητικότητας + RUL με διάστημα αβεβαιότητας (bootstrap υπολοίπων)."""
    k = np.asarray(k, float)
    y = np.asarray(y, float)
    cur = k[-1]
    future = cur + np.arange(1, horizon + 1)
    grid = np.concatenate([[cur], future])

    fleet_all = fleet_values(rf, grid, temp)
    fleet_shape = fleet_all[1:] - fleet_all[0]     # πόσο πέφτει το fleet από τώρα και μετά

    # Λίγα δεδομένα (π.χ. μόλις έγινε επαναβαθμονόμηση): μόνο fleet, αγκυρωμένο στην τελευταία μέτρηση
    if len(y) < MIN_POINTS_FIT:
        X = np.column_stack([grid, np.full(len(grid), temp)])
        trees = np.array([t.predict(X) for t in rf.estimators_])
        rel = trees[:, 1:] - trees[:, [0]]
        spread = rel.std(axis=0)
        mid = y[-1] + fleet_shape
        lo, hi = mid - 1.28 * spread, mid + 1.28 * spread
        return dict(cycles=future, mid=mid, lo=lo, hi=hi,
                    rul_p10=rul_from_curve(lo, eol), rul_p50=rul_from_curve(mid, eol),
                    rul_p90=rul_from_curve(hi, eol), w_local=0.0, mode="fleet")

    fit = fit_capacity_curve(k, y)
    w = blend_weight(k, y, rf, temp)
    mid = w * fit(future) + (1 - w) * (fit(np.array([cur]))[0] + fleet_shape)

    curves = [mid]
    if n_boot > 0:
        base = fit(k)
        resid = y - base
        rng = np.random.default_rng(seed)
        for _ in range(n_boot):
            fb = fit_capacity_curve(k, base + rng.choice(resid, size=len(resid)))
            curves.append(w * fb(future) + (1 - w) * (fb(np.array([cur]))[0] + fleet_shape))

    stack = np.vstack(curves)
    ruls = sorted(rul_from_curve(c, eol) for c in curves)
    return dict(cycles=future, mid=mid,
                lo=np.percentile(stack, 10, axis=0), hi=np.percentile(stack, 90, axis=0),
                rul_p10=_quantile(ruls, 0.1), rul_p50=rul_from_curve(mid, eol),
                rul_p90=_quantile(ruls, 0.9), w_local=w, mode="hybrid")


# ----------------------------------------------------------------------
# Ανίχνευση ανωμαλίας & αποφάσεις BMS
# ----------------------------------------------------------------------
def drop_zscore(q_hist):
    """Πόσο "παράξενη" είναι η τελευταία μεταβολή χωρητικότητας σε σχέση με τις προηγούμενες."""
    d = np.diff(q_hist)
    if len(d) < 8:
        return 0.0, 0.0
    base = d[-16:-1]
    med = np.median(base)
    sigma = max(1.4826 * np.median(np.abs(base - med)), 0.01)
    return (d[-1] - med) / sigma, d[-1]


def pick_c_rate(current, rul, fault_seen):
    if fault_seen:
        return 0.2                      # limp mode, μένει κλειδωμένο
    if rul <= 15:
        wanted = 0.4
    elif rul <= 35:
        wanted = 0.6
    else:
        wanted = 1.0
    if wanted > current and current in RELEASE_RUL and rul < RELEASE_RUL[current]:
        return current                  # υστέρηση, μην αλλάζεις πολιτική σε κάθε κύκλο
    return wanted


@st.cache_data(show_spinner=False)
def simulate_plant(bat_id, _bat_df, _rf, stress, auto, fault_cycle, eol):
    """Το "φυσικό" σύστημα. Ξεκινάει από τις πραγματικές μετρήσεις του NASA, αλλά
    η φθορά αλλάζει ανάλογα με το stress και με το C-rate που διάλεξε το BMS.
    Έτσι η εντολή του twin επηρεάζει πραγματικά την επόμενη μέτρηση (κλειστός βρόχος).
    Ό,τι αποφασίζεται σε κάθε κύκλο βασίζεται μόνο στο παρελθόν του."""
    caps = _bat_df["Capacity"].values
    cycles = _bat_df["cycle"].values
    r_base = _bat_df["r_mohm"].values
    temp = float(_bat_df["ambient_temperature"].iloc[0])
    n = len(caps)

    q = np.zeros(n)
    q[0] = caps[0]
    r = r_base.copy()
    c_hist = np.ones(n)
    c_rate = 1.0
    fault_idx = fault_cycle - 1 if fault_cycle else None
    fault_seen = False
    fault_detected_cycle = None
    eol_cycle = None
    events = []

    for i in range(1, n):
        dq = caps[i] - caps[i - 1]
        if dq < 0:
            dq *= stress * FADE_MULT[c_rate]      # το capacity regeneration (dq>0) μένει ως έχει
        q[i] = q[i - 1] + dq

        if fault_idx is not None and i >= fault_idx:
            r[i] = r_base[i] * FAULT_R_BUMP
        if fault_idx is not None and i == fault_idx:
            q[i] -= FAULT_DROP * q[i]

        cyc = i + 1

        # ανίχνευση βλάβης από την τηλεμετρία (όχι από flag)
        z, last_drop = drop_zscore(q[: i + 1])
        if not fault_seen and z < -6 and last_drop < -0.08:
            fault_seen = True
            fault_detected_cycle = cyc
            if auto:
                c_rate = 0.2
                act = "Limp mode: ισχύς και φόρτιση περιορίζονται στο 0.2C."
            else:
                act = "Auto-BMS κλειστό, δεν στάλθηκε καμία εντολή."
            events.append(dict(cycle=cyc, level="CRITICAL", action=act,
                               text=f"Εντοπίστηκε απότομη πτώση χωρητικότητας ({last_drop*1000:.0f} mAh)."))

        # περιοδική απόφαση πολιτικής φόρτισης από το twin
        if auto and not fault_seen and cyc >= 20 and cyc % DECISION_EVERY == 0:
            fc = forecast_future(cycles[: i + 1], q[: i + 1], temp, _rf, eol=eol, n_boot=0)
            new = pick_c_rate(c_rate, fc["rul_p50"], fault_seen)
            if new != c_rate:
                rul_txt = "άνω των 120" if np.isinf(fc["rul_p50"]) else fc["rul_p50"]
                events.append(dict(cycle=cyc, level="WARNING" if new < c_rate else "INFO",
                                   text=f"Το twin εκτιμά RUL ≈ {rul_txt} κύκλους.",
                                   action=f"Αλλαγή φόρτισης {c_rate:.1f}C → {new:.1f}C."))
                c_rate = new

        c_hist[i] = c_rate

        if eol_cycle is None and q[i] <= eol:
            eol_cycle = cyc
            events.append(dict(cycle=cyc, level="CRITICAL",
                               text=f"Η χωρητικότητα ({q[i]:.3f} Ah) έπεσε κάτω από το όριο EOL.",
                               action="Προγραμματισμός αντικατάστασης μπαταρίας."))

    return dict(q=q, r=r, c_hist=c_hist, events=events, eol_cycle=eol_cycle,
                fault_detected_cycle=fault_detected_cycle)


def run_twin(plant, cycles, temp, cyc, rf, eol, n_boot):
    """Μετά από βλάβη το twin ξεκινάει ξανά από το σημείο της βλάβης (επαναβαθμονόμηση)."""
    start = 0
    fd = plant["fault_detected_cycle"]
    if fd is not None and fd <= cyc:
        start = fd - 1
    return forecast_future(cycles[start:cyc], plant["q"][start:cyc], temp, rf, eol=eol, n_boot=n_boot)


def diagnose(cap, eol, rul, fault_active, auto, c_rate):
    if not auto:
        action = "Το auto-BMS είναι κλειστό: το twin παρακολουθεί αλλά δεν στέλνει εντολές."
    elif c_rate <= 0.2:
        action = "Το BMS είναι σε limp mode (0.2C)."
    elif c_rate < 1.0:
        action = f"Το BMS έχει περιορίσει τη φόρτιση στα {c_rate:.1f}C."
    else:
        action = "Το BMS λειτουργεί κανονικά, φόρτιση στα 1.0C."

    if fault_active:
        return "CRITICAL", "Εντοπίστηκε βλάβη κυψέλης: απότομη πτώση χωρητικότητας και άνοδος αντίστασης.", action
    if cap <= eol:
        return "CRITICAL", f"Τέλος ζωής: η χωρητικότητα ({cap:.3f} Ah) είναι κάτω από το όριο ({eol} Ah).", action
    if rul <= 15:
        return "CRITICAL", f"Επικείμενη αστοχία: το twin υπολογίζει περίπου {rul} κύκλους ζωής.", action
    if rul <= 35:
        return "WARNING", f"Αυξημένη φθορά: απομένουν περίπου {rul} κύκλοι μέχρι το EOL.", action
    return "OK", "Όλα καλά: οι μετρήσεις και το μοντέλο συμφωνούν.", action


def fmt_rul(fc, cap, eol):
    if cap <= eol:
        return "0", "έχει ήδη περάσει το EOL"
    p10, p50, p90 = fc["rul_p10"], fc["rul_p50"], fc["rul_p90"]
    if np.isinf(p50):
        return f">{HORIZON}", "πέρα από τον ορίζοντα πρόβλεψης"
    hi = f"{p90}" if np.isfinite(p90) else f">{HORIZON}"
    return f"{p50}", f"80% διάστημα: {p10}–{hi}"


# ----------------------------------------------------------------------
# Φόρτωση & sidebar
# ----------------------------------------------------------------------
st.title("🔋 Battery Digital Twin με κλειστό βρόχο ελέγχου")
st.caption("NASA Li-ion dataset · υβριδικό μοντέλο (fleet ML + τοπικό fit) · πρόβλεψη RUL με αβεβαιότητα · έλεγχος BMS")

try:
    all_data = load_data("metadata.csv")
except FileNotFoundError:
    st.error("Δεν βρήκα το αρχείο `metadata.csv` στον φάκελο της εφαρμογής.")
    st.stop()

valid_batteries = sorted(b for b in all_data["battery_id"].unique()
                         if (all_data["battery_id"] == b).sum() >= 30)
if not valid_batteries:
    st.error("Καμία μπαταρία δεν έχει αρκετούς κύκλους εκφόρτισης (χρειάζονται τουλάχιστον 30).")
    st.stop()

st.sidebar.header("Μπαταρία & όρια")
default_idx = valid_batteries.index("B0005") if "B0005" in valid_batteries else 0
selected_bat = st.sidebar.selectbox("Μπαταρία (Asset ID)", valid_batteries, index=default_idx)

bat_df = all_data[all_data["battery_id"] == selected_bat].reset_index(drop=True)
total_cycles = int(bat_df["cycle"].max())
bat_cycles = bat_df["cycle"].values
bat_temp = float(bat_df["ambient_temperature"].iloc[0])

eol_limit = st.sidebar.slider("Όριο τέλους ζωής, EOL (Ah)", 1.20, 1.60, 1.40, 0.05)
stress_factor = st.sidebar.slider("Καταπόνηση (οδήγηση / ταχυφόρτιση)", 1.0, 1.5, 1.0, 0.05,
                                  help="Στο 1.0 βλέπουμε τα πραγματικά δεδομένα του NASA. Πάνω από 1.0 η φθορά επιταχύνεται.")

st.sidebar.markdown("---")
st.sidebar.subheader("Έλεγχος BMS")
auto_mitigation = st.sidebar.toggle(
    "Αυτόματη επέμβαση BMS", value=True,
    help="Το twin αποφασίζει C-rate φόρτισης και το στέλνει πίσω στο BMS. Αυτό αλλάζει την επόμενη μέτρηση.")

st.sidebar.markdown("---")
st.sidebar.subheader("Ζωντανή ροή")

if st.session_state.get("active_bat") != selected_bat:
    st.session_state.update(active_bat=selected_bat, current_cycle=15, live_mode=False, fault_cycle=None)

c1, c2 = st.sidebar.columns(2)
if c1.button("▶ Έναρξη"):
    st.session_state.live_mode = True
if c2.button("⏸ Παύση"):
    st.session_state.live_mode = False

c3, c4 = st.sidebar.columns(2)
if c3.button("↺ Επαναφορά"):
    st.session_state.update(live_mode=False, current_cycle=15, fault_cycle=None)
if c4.button("⚡ Βλάβη"):
    st.session_state.fault_cycle = None if st.session_state.fault_cycle else st.session_state.current_cycle

refresh_s = st.sidebar.selectbox("Ρυθμός ανανέωσης", [0.5, 1.0, 2.0], index=1,
                                 format_func=lambda x: f"κάθε {x} δευτ.")

if not st.session_state.live_mode:
    st.session_state.current_cycle = st.sidebar.slider("Χειροκίνητη επιλογή κύκλου", 10, total_cycles,
                                                       min(st.session_state.current_cycle, total_cycles))

show_truth = st.sidebar.checkbox("Εμφάνιση πραγματικού μέλλοντος", value=True,
                                 help="Για αξιολόγηση: δείχνει τι θα συνέβαινε στην πραγματικότητα, ώστε να συγκρίνουμε με την πρόβλεψη.")

rf_model = train_fleet_model(all_data, selected_bat)


def get_plant(auto):
    return simulate_plant(selected_bat, bat_df, rf_model, stress_factor, auto,
                          st.session_state.fault_cycle, eol_limit)


tab_live, tab_whatif, tab_arch = st.tabs(["📡 Live twin", "🧪 Σενάρια & επαλήθευση", "🏗️ Αρχιτεκτονική"])

# ----------------------------------------------------------------------
# Tab 1: live
# ----------------------------------------------------------------------
with tab_live:
    @st.fragment(run_every=refresh_s if st.session_state.live_mode else None)
    def live_panel():
        ss = st.session_state
        if ss.live_mode:
            if ss.current_cycle < total_cycles:
                ss.current_cycle += 1
            else:
                ss.live_mode = False
                st.rerun()

        cyc = ss.current_cycle
        plant = get_plant(auto_mitigation)
        q, r, c_hist = plant["q"], plant["r"], plant["c_hist"]
        cap = float(q[cyc - 1])
        soh = cap / NOMINAL_AH * 100
        c_rate = float(c_hist[cyc - 1])
        fault_active = plant["fault_detected_cycle"] is not None and plant["fault_detected_cycle"] <= cyc

        fc = run_twin(plant, bat_cycles, bat_temp, cyc, rf_model, eol_limit, n_boot=15)

        # πόσο καλά τα πήγε το twin: σύγκριση με αυτό που πράγματι έγινε μετά
        mae10, rul_err = None, None
        if cyc + 10 <= len(q):
            mae10 = float(np.mean(np.abs(fc["mid"][:10] - q[cyc:cyc + 10])))
        if plant["eol_cycle"] is not None and np.isfinite(fc["rul_p50"]) and cap > eol_limit:
            rul_err = int(fc["rul_p50"] - max(plant["eol_cycle"] - cyc, 0))

        rul_txt, rul_sub = fmt_rul(fc, cap, eol_limit)
        status, msg, action = diagnose(cap, eol_limit, fc["rul_p50"], fault_active, auto_mitigation, c_rate)

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Κύκλος", f"{cyc} / {total_cycles}", "ζωντανή ροή" if ss.live_mode else "σε παύση",
                  delta_color="off")
        k2.metric("State of Health", f"{soh:.1f}%", f"{cap:.3f} Ah", delta_color="off")
        k3.metric("RUL (κύκλοι)", rul_txt, rul_sub, delta_color="off")
        r_label = "μέτρηση Re+Rct" if bat_df["r_measured"].iloc[0] else "εκτίμηση (δεν υπάρχουν Re/Rct)"
        k4.metric("Αντίσταση", f"{r[cyc - 1]:.0f} mΩ", r_label, delta_color="off")
        k5.metric("Σφάλμα πρόβλεψης (10 κύκλοι)", f"{mae10:.3f} Ah" if mae10 is not None else "—",
                  f"σφάλμα RUL: {rul_err:+d} κύκλοι" if rul_err is not None else "σφάλμα RUL: —",
                  delta_color="off")

        if fc["mode"] == "fleet":
            st.caption("Το twin επαναβαθμονομήθηκε μετά τη βλάβη και προς το παρόν στηρίζεται στη γνώση του στόλου.")
        else:
            st.caption(f"Υβριδικό μοντέλο: {fc['w_local']*100:.0f}% τοπικό fit, {(1-fc['w_local'])*100:.0f}% στόλος "
                       f"(τα βάρη προσαρμόζονται από backtest στους τελευταίους κύκλους).")

        col_a, col_b = st.columns([1.4, 1])
        with col_a:
            {"CRITICAL": st.error, "WARNING": st.warning, "OK": st.success}[status](msg)
        with col_b:
            st.info(f"**BMS:** {action}")

        # γράφημα
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=bat_cycles[:cyc], y=q[:cyc], mode="lines+markers",
                                 name="Μετρήσεις (τηλεμετρία)", line=dict(color="#00CC96", width=3),
                                 marker=dict(size=4)))
        if show_truth and cyc < len(q):
            fig.add_trace(go.Scatter(x=bat_cycles[cyc - 1:], y=q[cyc - 1:], mode="lines",
                                     name="Πραγματικό μέλλον", line=dict(color="rgba(200,200,200,0.45)", width=2)))
        fig.add_trace(go.Scatter(x=np.concatenate([fc["cycles"], fc["cycles"][::-1]]),
                                 y=np.concatenate([fc["hi"], fc["lo"][::-1]]),
                                 fill="toself", fillcolor="rgba(0,180,216,0.18)",
                                 line=dict(width=0), name="Αβεβαιότητα 80%", hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=fc["cycles"], y=fc["mid"], mode="lines", name="Πρόβλεψη twin",
                                 line=dict(color="#00B4D8", width=3)))

        changes = [e["cycle"] for e in plant["events"] if e["cycle"] <= cyc and "C" in e["action"]]
        if changes:
            fig.add_trace(go.Scatter(x=changes, y=[q[c - 1] for c in changes], mode="markers",
                                     name="Εντολή BMS", marker=dict(color="#FFA15A", size=11, symbol="diamond")))
        if ss.fault_cycle and cyc >= ss.fault_cycle:
            fig.add_trace(go.Scatter(x=[ss.fault_cycle], y=[q[ss.fault_cycle - 1]], mode="markers",
                                     name="Βλάβη", marker=dict(color="red", size=14, symbol="x")))
        fig.add_hline(y=eol_limit, line_dash="dot", line_color="#FF4B4B",
                      annotation_text=f"EOL {eol_limit} Ah")
        fig.update_layout(title=f"Μπαταρία {selected_bat}: μετρήσεις και πρόβλεψη του twin",
                          xaxis_title="Κύκλος", yaxis_title="Χωρητικότητα (Ah)",
                          yaxis=dict(range=[min(1.0, float(q.min()) - 0.05), 2.1]),
                          template="plotly_dark", height=430, margin=dict(l=20, r=20, t=50, b=20),
                          legend=dict(orientation="h", y=-0.2))
        st.plotly_chart(fig)

        c_log, c_data = st.columns([1.3, 1])
        with c_log:
            st.subheader("Ιστορικό συμβάντων & εντολών")
            past = [e for e in plant["events"] if e["cycle"] <= cyc][::-1][:8]
            if past:
                for e in past:
                    st.text(f"Κύκλος {e['cycle']:>3} | {e['text']} → {e['action']}")
            else:
                st.info("Κανένα συμβάν ακόμα, το twin παρακολουθεί τη ροή.")
        with c_data:
            st.subheader("Τελευταίες μετρήσεις")
            lo_i = max(cyc - 5, 0)
            recent = pd.DataFrame({
                "Κύκλος": bat_cycles[lo_i:cyc],
                "Χωρητικότητα (Ah)": q[lo_i:cyc].round(3),
                "SoH (%)": (q[lo_i:cyc] / NOMINAL_AH * 100).round(1),
                "R (mΩ)": r[lo_i:cyc].round(0),
                "C-rate": c_hist[lo_i:cyc],
            })
            st.dataframe(recent, hide_index=True)

    live_panel()

# ----------------------------------------------------------------------
# Tab 2: σενάρια και επαλήθευση
# ----------------------------------------------------------------------
with tab_whatif:
    st.subheader("Τι κερδίζουμε από τον έλεγχο του BMS;")
    st.caption("Ίδια μπαταρία, ίδιες παράμετροι, δύο σενάρια. Στο σενάριο με BMS το twin αποφασίζει μόνο με όσα έχει δει μέχρι κάθε κύκλο.")

    on = get_plant(True)
    off = get_plant(False)
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=bat_cycles, y=off["q"], name="Χωρίς BMS", line=dict(color="#EF553B", dash="dash")))
    fig2.add_trace(go.Scatter(x=bat_cycles, y=on["q"], name="Με BMS", line=dict(color="#00CC96", width=3)))
    fig2.add_hline(y=eol_limit, line_dash="dot", line_color="#FF4B4B", annotation_text="EOL")
    fig2.update_layout(template="plotly_dark", height=380, xaxis_title="Κύκλος", yaxis_title="Χωρητικότητα (Ah)",
                       margin=dict(l=20, r=20, t=30, b=20), legend=dict(orientation="h", y=-0.25))
    st.plotly_chart(fig2)

    e_on, e_off = on["eol_cycle"], off["eol_cycle"]
    m1, m2, m3 = st.columns(3)
    m1.metric("EOL χωρίς BMS", f"κύκλος {e_off}" if e_off else "δεν φτάνει στο dataset")
    m2.metric("EOL με BMS", f"κύκλος {e_on}" if e_on else "δεν φτάνει στο dataset")
    if e_off and e_on:
        m3.metric("Κέρδος", f"{e_on - e_off:+d} κύκλοι")
    elif e_off and not e_on:
        m3.metric("Κέρδος", f"> {total_cycles - e_off} κύκλοι")
    else:
        m3.metric("Κέρδος", "—")
    st.caption("Προσοχή: το κέρδος εξαρτάται από τον πίνακα `FADE_MULT` στον κώδικα. Είναι παραδοχή και όχι κάτι που μετρήθηκε στο NASA dataset.")

    st.markdown("---")
    st.subheader("Πόσο σωστά προβλέπει το twin το RUL;")
    st.caption("Σε διάφορους κύκλους κρύβουμε το μέλλον, ζητάμε πρόβλεψη και συγκρίνουμε με το τι έγινε πραγματικά.")

    if st.button("Τρέξε την επαλήθευση"):
        plant = get_plant(auto_mitigation)
        if plant["eol_cycle"] is None:
            st.info("Σε αυτές τις ρυθμίσεις η μπαταρία δεν φτάνει στο EOL μέσα στο dataset, άρα δεν υπάρχει πραγματικό RUL για σύγκριση.")
        else:
            rows = []
            with st.spinner("Υπολογίζω..."):
                for cp in range(30, plant["eol_cycle"], 15):
                    f = run_twin(plant, bat_cycles, bat_temp, cp, rf_model, eol_limit, n_boot=15)
                    true_rul = plant["eol_cycle"] - cp
                    p50 = f["rul_p50"]
                    inside = f["rul_p10"] <= true_rul <= f["rul_p90"]
                    rows.append({"Κύκλος": cp, "Πραγματικό RUL": true_rul,
                                 "Πρόβλεψη RUL": int(p50) if np.isfinite(p50) else f">{HORIZON}",
                                 "Σφάλμα": int(p50 - true_rul) if np.isfinite(p50) else None,
                                 "Εντός 80% διαστήματος": "ναι" if inside else "όχι"})
            res = pd.DataFrame(rows)
            st.dataframe(res, hide_index=True)
            errs = res["Σφάλμα"].dropna().abs()
            if len(errs):
                st.metric("Μέσο απόλυτο σφάλμα RUL", f"{errs.mean():.1f} κύκλοι")

# ----------------------------------------------------------------------
# Tab 3: αρχιτεκτονική
# ----------------------------------------------------------------------
with tab_arch:
    st.subheader("Πώς δουλεύει το twin")
    st.markdown("""
**1. Φυσικό σύστημα (`simulate_plant`).** Ξεκινάει από τις πραγματικές μετρήσεις χωρητικότητας του NASA dataset.
Η μπαταρία εδώ είναι προσομοιωμένη: η φθορά της επηρεάζεται από την καταπόνηση και από το C-rate φόρτισης που ζητάει το BMS.

**2. Ροή τηλεμετρίας.** Κάθε κύκλος φέρνει χωρητικότητα, αντίσταση (Re+Rct από τις μετρήσεις impedance, όταν υπάρχουν) και θερμοκρασία περιβάλλοντος.

**3. Υβριδικό ψηφιακό μοντέλο (`forecast_future`).**
- Τοπικό διπλό εκθετικό fit στην ιστορία της συγκεκριμένης μπαταρίας.
- Random Forest εκπαιδευμένο στις *άλλες* μπαταρίες, ώστε να μη βλέπει τα δεδομένα της ενεργής.
- Τα βάρη τους δεν είναι σταθερά: προκύπτουν από backtest στους τελευταίους κύκλους.
- Η αβεβαιότητα βγαίνει με bootstrap των υπολοίπων και δίνει διάστημα 80% για χωρητικότητα και RUL.

**4. Διάγνωση & πρόγνωση.** SoH, RUL με διάστημα, και ανίχνευση βλάβης από την ίδια την τηλεμετρία (απότομη πτώση σε σχέση με τη συνήθη διακύμανση). Η βλάβη δεν "ανάβει" με flag, εντοπίζεται.

**5. Κλειστός βρόχος (`pick_c_rate`).** Το twin διαβάζει την τηλεμετρία, εκτιμά RUL και διαλέγει C-rate (1.0 / 0.6 / 0.4 / 0.2). Η εντολή επιστρέφει στο φυσικό σύστημα και αλλάζει τις επόμενες μετρήσεις. Υπάρχει υστέρηση ώστε να μη χτυπάει η πολιτική πάνω-κάτω.

**Επαλήθευση.** Η καρτέλα "Σενάρια & επαλήθευση" συγκρίνει με/χωρίς BMS και μετράει πόσο κοντά ήταν η πρόβλεψη RUL στο πραγματικό.

**Περιορισμοί (να τους αναφέρεις στην εργασία).**
- Η επίδραση του C-rate στη φθορά (`FADE_MULT`) είναι παραδοχή, γιατί το NASA dataset έχει σταθερό ρεύμα φόρτισης.
- Η βλάβη κυψέλης είναι συνθετική, προσομοιώνεται με απότομη πτώση 12% και άνοδο αντίστασης 30%.
- Η αυτονομία δεν εμφανίζεται πια, γιατί ήταν σκέτη εκτίμηση χωρίς πραγματική βάση.
""")

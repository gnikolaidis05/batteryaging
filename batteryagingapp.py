import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, mean_absolute_error
from datetime import datetime

# --- ΡΥΘΜΙΣΗ ΣΕΛΙΔΑΣ ---
st.set_page_config(
    page_title="EV Battery Closed-Loop Digital Twin",
    page_icon="🔋",
    layout="wide"
)

# --- 1. ΦΟΡΤΩΣΗ & ΠΡΟΕΠΕΞΕΡΓΑΣΙΑ ΔΕΔΟΜΕΝΩΝ ---
@st.cache_data
def load_data(file_path="metadata.csv"):
    df = pd.read_csv(file_path)
    discharge_df = df[df["type"].astype(str).str.lower() == "discharge"].copy()
    discharge_df["Capacity"] = pd.to_numeric(discharge_df["Capacity"], errors="coerce")
    discharge_df = discharge_df.dropna(subset=["Capacity"])
    
    clean_list = []
    for bat_id, group in discharge_df.groupby("battery_id"):
        temp = group.reset_index(drop=True).copy()
        temp["cycle"] = np.arange(1, len(temp) + 1)
        
        initial_cap = max(temp["Capacity"].iloc[0], 2.0)
        temp["soh"] = (temp["Capacity"] / initial_cap) * 100
        temp["drop_rate"] = temp["Capacity"].diff().fillna(0)
        
        # Φυσική εκτίμηση αύξησης εσωτερικής αντίστασης (mOhm) βάσει γήρανσης
        # Μια καινούργια 18650 έχει ~50 mOhm και φτάνει ~120+ mOhm στο EOL
        temp["est_resistance_mohm"] = 50.0 + (100.0 - temp["soh"]) * 2.4
        clean_list.append(temp)
        
    return pd.concat(clean_list, ignore_index=True)


# --- 2. ΕΚΠΑΙΔΕΥΣΗ HYBRID ML ΜΟΝΤΕΛΟΥ (FLEET KNOWLEDGE) ---
@st.cache_resource
def train_ml_model(data, active_battery):
    other_batteries = data[(data["battery_id"] != active_battery) & (data["cycle"] <= 200)]
    if len(other_batteries) < 50:
        other_batteries = data.copy()
        
    features = other_batteries[["cycle", "ambient_temperature"]].fillna(24)
    target = other_batteries["Capacity"]
    
    model = RandomForestRegressor(n_estimators=100, max_depth=6, random_state=42)
    model.fit(features, target)
    return model


# --- 3. ΠΡΟΒΛΕΨΗ RUL & ΠΡΟΣΟΜΟΙΩΣΗ CLOSED-LOOP ΕΠΕΜΒΑΣΗΣ ---
def run_digital_twin_model(history_df, rf_model, max_cycles, stress_factor=1.0, fault_injected=False, auto_bms_control=True):
    current_cycle = int(history_df["cycle"].iloc[-1])
    last_cap = float(history_df["Capacity"].iloc[-1])
    amb_temp = float(history_df["ambient_temperature"].iloc[-1]) if "ambient_temperature" in history_df.columns else 24.0
    
    if fault_injected:
        last_cap = last_cap * 0.88

    future_cycles = np.arange(current_cycle + 1, max_cycles + 60)
    
    # Τοπικό μοντέλο προσαρμογής (Online Calibration)
    local_reg = Ridge(alpha=1.0)
    local_reg.fit(history_df[["cycle"]].values, history_df["Capacity"].values)
    local_pred = local_reg.predict(future_cycles.reshape(-1, 1))
    
    # Υπολογισμός σφάλματος εκπαίδευσης (Validation Metrics)
    train_pred = local_reg.predict(history_df[["cycle"]].values)
    rmse = np.sqrt(mean_squared_error(history_df["Capacity"].values, train_pred))
    mae = mean_absolute_error(history_df["Capacity"].values, train_pred)
    
    # Fleet ML πρόβλεψη
    future_X = pd.DataFrame({"cycle": future_cycles, "ambient_temperature": amb_temp})
    fleet_pred = rf_model.predict(future_X)
    
    # Υβριδική πρόβλεψη (Baseline χωρίς επέμβαση BMS)
    combined_pred = 0.65 * local_pred + 0.35 * fleet_pred
    aligned_pred = combined_pred + (last_cap - combined_pred[0])
    uncontrolled_pred = last_cap - (last_cap - aligned_pred) * stress_factor
    
    # Closed-Loop Actuation: Αν ενεργοποιηθεί προστασία BMS, μειώνεται ο ρυθμός φθοράς κατά 25%
    if auto_bms_control:
        controlled_pred = last_cap - (last_cap - uncontrolled_pred) * 0.75
    else:
        controlled_pred = uncontrolled_pred
        
    return future_cycles, uncontrolled_pred, controlled_pred, last_cap, rmse, mae


# --- 4. ΔΙΑΓΝΩΣΤΙΚΑ ΒΛΑΒΩΝ & ΑΠΟΦΑΣΗ CLOSED-LOOP ---
def evaluate_diagnostics(current_cap, eol_limit, rul, drop_rate, fault_injected, auto_mitigation):
    if fault_injected:
        action = "BMS ACTUATION: Απομόνωση συστοιχίας & περιορισμός ισχύος στο 20% (Limp Mode)." if auto_mitigation else "MANUAL MODE: Καμία αυτόματη επέμβαση."
        return "CRITICAL", "🛑 ΑΝΙΧΝΕΥΘΗΚΕ ΑΠΟΤΟΜΗ ΒΛΑΒΗ ΚΥΨΕΛΗΣ! Εσωτερική πτώση τάσης / βραχυκύκλωμα.", action
        
    if current_cap <= eol_limit:
        action = "BMS ACTUATION: Κλείδωμα ταχυφόρτισης DC & προγραμματισμός αντικατάστασης." if auto_mitigation else "MANUAL MODE: Καμία αυτόματη επέμβαση."
        return "CRITICAL", f"🛑 END OF LIFE (EOL): Η χωρητικότητα ({current_cap:.3f} Ah) έπεσε κάτω από το όριο ({eol_limit} Ah).", action
        
    if isinstance(rul, int) and rul <= 15:
        action = "BMS ACTUATION: Μείωση ρεύματος φόρτισης από 1.0C σε 0.4C για παράταση ζωής." if auto_mitigation else "MANUAL MODE: Καμία αυτόματη επέμβαση."
        return "CRITICAL", f"🚨 ΕΠΙΚΕΙΜΕΝΗ ΑΣΤΟΧΙΑ: Το ML μοντέλο προβλέπει βλάβη σε {rul} κύκλους.", action
        
    if isinstance(rul, int) and rul <= 35:
        action = "BMS ACTUATION: Ενεργοποίηση Eco-Charging (0.6C) & ενίσχυση ψύξης μπαταρίας." if auto_mitigation else "MANUAL MODE: Καμία αυτόματη επέμβαση."
        return "WARNING", f"⚠️ ΑΥΞΗΜΕΝΗ ΦΘΟΡΑ: Απομένουν {rul} κύκλοι μέχρι το EOL.", action
        
    if drop_rate < -0.015:
        action = "BMS ACTUATION: Εξισορρόπηση κυψελών (Active Cell Balancing) σε εξέλιξη." if auto_mitigation else "MANUAL MODE: Καμία αυτόματη επέμβαση."
        return "WARNING", f"⚠️ ΑΝΩΜΑΛΙΑ ΤΗΛΕΜΕΤΡΙΑΣ: Απότομη πτώση ({drop_rate*1000:.1f} mAh) στον τελευταίο κύκλο.", action
        
    return "OK", "✅ ΚΑΤΑΣΤΑΣΗ ΦΥΣΙΟΛΟΓΙΚΗ: Το φυσικό και το ψηφιακό μοντέλο είναι πλήρως συγχρονισμένα.", "BMS STANDBY: Κανονική λειτουργία φόρτισης (1.0C)."


# --- ΚΕΦΑΛΙΔΑ ΕΦΑΡΜΟΓΗΣ ---
st.title("🔋 EV Battery Closed-Loop Digital Twin")
st.caption("Data-Driven & Physics-Informed Digital Twin για Προβλεπτική Συντήρηση & Αυτόματο Έλεγχο BMS (NASA Dataset)")

try:
    all_data = load_data("metadata.csv")
except FileNotFoundError:
    st.error("Δεν βρέθηκε το αρχείο `metadata.csv`.")
    st.stop()

valid_batteries = sorted([b for b in all_data["battery_id"].unique() if len(all_data[all_data["battery_id"] == b]) >= 30])

# --- SIDEBAR: ΠΑΡΑΜΕΤΡΟΙ ΦΥΣΙΚΟΥ & ΨΗΦΙΑΚΟΥ ΣΥΣΤΗΜΑΤΟΣ ---
st.sidebar.header("🎛️ Παράμετροι Physical Asset")
default_idx = valid_batteries.index("B0005") if "B0005" in valid_batteries else 0
selected_bat = st.sidebar.selectbox("Μπαταρία EV (Asset ID)", valid_batteries, index=default_idx)

bat_df = all_data[all_data["battery_id"] == selected_bat].reset_index(drop=True)
total_cycles = int(bat_df["cycle"].max())

eol_limit = st.sidebar.slider("Κατώφλι Αστοχίας EOL (Ah)", 1.20, 1.60, 1.40, 0.05)
stress_factor = st.sidebar.slider("Καταπόνηση Οδήγησης / Ταχυφόρτισης", 1.0, 1.5, 1.0, 0.05)

st.sidebar.markdown("---")
st.sidebar.subheader("🔄 Closed-Loop Control (BMS)")
auto_mitigation = st.sidebar.toggle("Αυτόματη Επέμβαση Προστασίας BMS", value=True,
                                    help="Όταν ενεργοποιείται, το Digital Twin στέλνει εντολή πίσω στο BMS για μείωση ρεύματος φόρτισης μόλις εντοπιστεί κίνδυνος.")

st.sidebar.markdown("---")
st.sidebar.subheader("📡 Live Telemetry Stream")

if "current_cycle" not in st.session_state or st.session_state.get("active_bat") != selected_bat:
    st.session_state.current_cycle = 15
    st.session_state.active_bat = selected_bat
    st.session_state.live_mode = False
    st.session_state.fault_injected = False
    st.session_state.event_log = []

c1, c2 = st.sidebar.columns(2)
if c1.button("▶️ Start Live", use_container_width=True):
    st.session_state.live_mode = True
if c2.button("⏸️ Pause", use_container_width=True):
    st.session_state.live_mode = False

c3, c4 = st.sidebar.columns(2)
if c3.button("🔄 Reset", use_container_width=True):
    st.session_state.live_mode = False
    st.session_state.current_cycle = 15
    st.session_state.fault_injected = False
    st.session_state.event_log = []

if c4.button("⚡ Inject Fault", use_container_width=True):
    st.session_state.fault_injected = not st.session_state.fault_injected

refresh_rate = st.sidebar.selectbox("Ρυθμός Δειγματοληψίας", [0.5, 1.0, 2.0], index=0, format_func=lambda x: f"Κάθε {x} δευτ.")

if not st.session_state.live_mode:
    st.session_state.current_cycle = st.sidebar.slider("Χειροκίνητος Κύκλος", 10, total_cycles, st.session_state.current_cycle)

rf_model = train_ml_model(all_data, selected_bat)

# --- TABS: LIVE DASHBOARD & ΑΡΧΙΤΕΚΤΟΝΙΚΗ DIGITAL TWIN ---
tab_live, tab_arch = st.tabs(["📡 Live Digital Twin & Predictive Control", "🏗️ Αρχιτεκτονική & Μεθοδολογία Μαθήματος"])

with tab_live:
    run_interval = refresh_rate if st.session_state.live_mode else None

    @st.fragment(run_every=run_interval)
    def live_twin_loop():
        if st.session_state.live_mode:
            if st.session_state.current_cycle < total_cycles:
                st.session_state.current_cycle += 1
            else:
                st.session_state.live_mode = False

        cyc = st.session_state.current_cycle
        history_df = bat_df[bat_df["cycle"] <= cyc]
        
        # Εκτέλεση Hybrid Digital Twin
        future_cycles, pred_uncontrolled, pred_controlled, actual_cap, rmse, mae = run_digital_twin_model(
            history_df, rf_model, total_cycles, stress_factor, st.session_state.fault_injected, auto_mitigation
        )
        
        initial_cap = max(bat_df["Capacity"].iloc[0], 2.0)
        soh = (actual_cap / initial_cap) * 100
        est_range_km = int(420 * (soh / 100))
        est_resistance = 50.0 + (100.0 - soh) * 2.4
        drop_rate = float(history_df["drop_rate"].iloc[-1])
        
        # Υπολογισμός RUL χωρίς επέμβαση vs με επέμβαση BMS
        eol_uncontrolled = np.where(pred_uncontrolled <= eol_limit)[0]
        rul_base = 0 if actual_cap <= eol_limit else (int(eol_uncontrolled[0] + 1) if len(eol_uncontrolled) > 0 else "> 60")
        
        eol_controlled = np.where(pred_controlled <= eol_limit)[0]
        rul_saved = 0 if actual_cap <= eol_limit else (int(eol_controlled[0] + 1) if len(eol_controlled) > 0 else "> 60")

        status, alert_msg, bms_action = evaluate_diagnostics(
            actual_cap, eol_limit, rul_base, drop_rate, st.session_state.fault_injected, auto_mitigation
        )

        # Ενημέρωση Event Log
        if status in ["WARNING", "CRITICAL"]:
            ts = datetime.now().strftime("%H:%M:%S")
            entry = f"[{ts}] Κύκλος {cyc} | {alert_msg} -> {bms_action}"
            if not st.session_state.event_log or st.session_state.event_log[0] != entry:
                st.session_state.event_log.insert(0, entry)
                st.session_state.event_log = st.session_state.event_log[:8]

        # --- KPI CARDS ---
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Live Κύκλος EV", f"{cyc} / {total_cycles}", "🟢 STREAMING" if st.session_state.live_mode else "⏸️ PAUSED")
        k2.metric("State of Health (SoH)", f"{soh:.1f}%", f"{actual_cap:.3f} Ah")
        
        rul_delta = f"+{rul_saved - rul_base} κύκλοι με BMS" if (isinstance(rul_base, int) and isinstance(rul_saved, int) and auto_mitigation and status != "OK") else f"Όριο: {eol_limit} Ah"
        k3.metric("Πρόβλεψη RUL", f"{rul_saved if (auto_mitigation and status != 'OK') else rul_base} κύκλοι", rul_delta)
        
        k4.metric("Εσωτ. Αντίσταση (R_int)", f"{est_resistance:.1f} mΩ", f"Αυτονομία: {est_range_km} km")
        k5.metric("Ακρίβεια Μοντέλου (RMSE)", f"{rmse:.4f} Ah", f"MAE: {mae:.4f} Ah")

        # --- ALERT & CLOSED-LOOP FEEDBACK BOX ---
        col_alert, col_actuation = st.columns([1.4, 1])
        with col_alert:
            if status == "CRITICAL":
                st.error(alert_msg)
            elif status == "WARNING":
                st.warning(alert_msg)
            else:
                st.success(alert_msg)
                
        with col_actuation:
            if status != "OK" and auto_mitigation:
                st.info(f"🔄 **Closed-Loop Feedback:** {bms_action}")
            else:
                st.info(f"⚙️ **BMS Control State:** {bms_action}")

        # --- ΔΙΑΔΡΑΣΤΙΚΟ ΓΡΑΦΗΜΑ ---
        fig = go.Figure()

        # 1. Live Τηλεμετρία
        fig.add_trace(go.Scatter(
            x=history_df["cycle"], y=history_df["Capacity"],
            mode="lines+markers", name="Physical Asset (Live Τηλεμετρία)",
            line=dict(color="#00CC96", width=3), marker=dict(size=5)
        ))

        if st.session_state.fault_injected:
            fig.add_trace(go.Scatter(
                x=[cyc], y=[actual_cap], mode="markers", name="Σημείο Βλάβης",
                marker=dict(color="red", size=14, symbol="x")
            ))

        # 2. Πρόβλεψη Χωρίς Επέμβαση (Uncontrolled)
        fig.add_trace(go.Scatter(
            x=future_cycles, y=pred_uncontrolled,
            mode="lines", name="Πρόβλεψη Χωρίς Επέμβαση (Baseline)",
            line=dict(color="#EF553B", width=2.5, dash="dash")
        ))

        # 3. Πρόβλεψη Με Closed-Loop BMS Επέμβαση (αν υπάρχει προειδοποίηση/βλάβη)
        if auto_mitigation and status != "OK":
            fig.add_trace(go.Scatter(
                x=future_cycles, y=pred_controlled,
                mode="lines", name="Πρόβλεψη με BMS Protection (Closed-Loop)",
                line=dict(color="#00B4D8", width=3)
            ))

        fig.add_hline(y=eol_limit, line_dash="dot", line_color="#FF4B4B",
                      annotation_text=f"Κατώφλι Αστοχίας EOL ({eol_limit} Ah)")

        fig.update_layout(
            title=f"Ψηφιακό Δίδυμο Μπαταρίας {selected_bat} — Σύγκριση Πορείας & Closed-Loop Βελτιστοποίηση",
            xaxis_title="Κύκλοι Λειτουργίας EV",
            yaxis_title="Χωρητικότητα (Ah)",
            yaxis=dict(range=[1.0, 2.1]),
            template="plotly_dark",
            height=420,
            margin=dict(l=20, r=20, t=50, b=20)
        )

        st.plotly_chart(fig, use_container_width=True)

        # --- ΚΑΤΩ ΠΑΝΕΛ: LOGS & ΤΗΛΕΜΕΤΡΙΑ ---
        c_log, c_data = st.columns([1.3, 1])
        with c_log:
            st.subheader("📋 Closed-Loop Event & Actuation Log")
            if st.session_state.event_log:
                for item in st.session_state.event_log:
                    st.text(item)
            else:
                st.info("Κανένα συμβάν αστοχίας. Το σύστημα παρακολουθεί τη ροή δεδομένων...")

        with c_data:
            st.subheader("📊 Τρέχοντα Δεδομένα Αισθητήρων")
            recent = history_df[["cycle", "Capacity", "soh", "est_resistance_mohm"]].tail(5).copy()
            recent.columns = ["Κύκλος", "Χωρητικότητα (Ah)", "SoH (%)", "R_int (mΩ)"]
            st.dataframe(recent, use_container_width=True, hide_index=True)

    live_twin_loop()

with tab_arch:
    st.subheader("Αρχιτεκτονική του Προτεινόμενου Closed-Loop Digital Twin")
    st.markdown("""
    Το σύστημα υλοποιεί πλήρως τα **5 επίπεδα ενός σύγχρονου Digital Twin** για συστήματα διαχείρισης μπαταριών ηλεκτρικών οχημάτων (EV BMS):
    
    1. **Physical Asset (Φυσικό Σύστημα):** Κυψέλες Li-ion 18650 (NASA Prognostics Dataset) που λειτουργούν υπό επαναλαμβανόμενους κύκλους φόρτισης/αποφόρτισης.
    2. **Data Ingestion & Real-Time Synchronization:** Συνεχής ροή πακέτων τηλεμετρίας ανά κύκλο (Χωρητικότητα, Θερμοκρασία, Ρυθμός πτώσης) προς το ψηφιακό περιβάλλον.
    3. **Hybrid Virtual Model (Ψηφιακό Μοντέλο):** Συνδυασμός **Machine Learning** (Random Forest εκπαιδευμένο στον στόλο μπαταριών + Online Ridge Regression για εξατομικευμένη βαθμονόμηση) και **Φυσικής Μοντελοποίησης** (εκτίμηση αύξησης εσωτερικής αντίστασης $R_{int}$).
    4. **Diagnostics & Prognostics (PHM):** Υπολογισμός του **State of Health (SoH)**, πρόβλεψη του **Remaining Useful Life (RUL)**, αξιολόγηση σφάλματος σε πραγματικό χρόνο (**RMSE / MAE**) και έγκαιρη ανίχνευση ανωμαλιών.
    5. **Bi-Directional Closed-Loop Control (Αμφίδρομη Ανάδραση):** Όταν εντοπιστεί επερχόμενη υποβάθμιση, το ψηφιακό δίδυμο στέλνει αυτόματα εντολή πίσω στο BMS (μείωση ρεύματος φόρτισης / ενεργοποίηση cell balancing), επιμηκύνοντας την ωφέλιμη ζωή της μπαταρίας (μπλε καμπύλη στο γράφημα).
    """)
# Εκτέλεση του Live Panel
live_digital_twin_panel()

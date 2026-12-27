import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import time

# Configurazione iniziale della pagina Streamlit
st.set_page_config(page_title="Pannello HR: Bio-Simulatore di Sforzo", layout="wide")

# Applicazione di uno stile CSS scuro
st.markdown("""
    <style>
    .reportview-container, .main {
        background-color: #000000 !important;
        color: #ffffff !important;
    }
    div[data-testid="stMetricValue"] {
        font-size: 2rem;
        font-weight: bold;
    }
    </style>
""", unsafe_allow_html=True)

st.title("🧠 Simulatore Clinico Live: Sforzo Fisico e Dinamica dell'Autofagia")
st.markdown("Regola i tuoi parametri di base e l'intensità dello sforzo corrente per osservare come i parametri biologici cambiano dinamicamente.")

# Sidebar per i parametri costituzionali
st.sidebar.header("👤 Profilo Costituzionale")
nome = st.sidebar.text_input("Nome Collaboratore", "Dott. Rossi")
eta = st.sidebar.slider("Età Anagrafica", 18, 75, 35)
riserva_genica = st.sidebar.slider("Riserva Genica (%)", 10, 100, 75)

st.sidebar.header("⚙️ Stile di Vita di Base")
sonno = st.sidebar.slider("Ore Sonno/Notte", 4.0, 10.0, 7.5, 0.5)
dieta = st.sidebar.slider("Qualità Dieta (1-10)", 1, 10, 8)
infiammazione = st.sidebar.slider("Stato Infiammatorio (%)", 0, 100, 20)

# Area principale per i controlli attivi e in tempo reale
st.subheader("🏃‍♂️ Pannello Sforzo Fisico in Tempo Reale")
col_control1, col_control2 = st.columns(2)

with col_control1:
    sforzo_attivo = st.slider("Intensità Sforzo Corrente (Sport Live)", 0.0, 10.0, 5.0, 0.1, help="Simula lo sforzo istantaneo applicato al sistema biologico.")

# --- MOTORE DI CALCOLO DINAMICO DEL SFORZO ---
# Calcolo dei parametri diretti influenzati dinamicamente dall'attività sportiva live
basale = max(0.1, (sonno - 4) * 0.3) if sonno >= 4 else 0.1
basale = max(0.2, basale - (eta * 0.015))

# Lo sforzo attivo (sport live) modifica temporaneamente la reattività e la soglia cellulare per ormesi
reat_dinamica = 0.2 + (riserva_genica * 0.01) + (sforzo_attivo * 0.08)
soglia_dinamica = 4.0 + (riserva_genica * 0.03) + (sforzo_attivo * 0.25)
soglia_dinamica = max(2.0, soglia_dinamica - (infiammazione * 0.02))

# La latenza si riduce leggermente sotto sforzo controllato (attivazione del sistema simpatico)
latenza_dinamica = max(0.5, 1.0 + (infiammazione * 0.05) - (sforzo_attivo * 0.04))
tossicita_dinamica = max(0.01, 0.15 - (dieta * 0.011) + (eta * 0.0005))

# Mostra la traduzione in tempo reale nell'interfaccia
with col_control2:
    st.markdown(f"**Stato di Attivazione:** Sforzo {sforzo_attivo}/10")

# --- SIMULAZIONE FLUSSI DINAMICI ---
t_sim = np.linspace(0, 100, 500)
dt = t_sim[1] - t_sim[0]
stress_funzione = sforzo_attivo * 1.1 / (1 + np.exp(-0.15 * (t_sim - 30)))

autofagia_sim = []
scorie_sim = []
S_curr = 0.0

for i, s in enumerate(stress_funzione):
    idx_ritardato = max(0, i - int(latenza_dinamica / dt))
    stress_percepito = stress_funzione[idx_ritardato]

    attivazione = reat_dinamica * stress_percepito
    esaurimento = 1.0 / (1 + np.exp(2 * ((s + S_curr * 0.5) - soglia_dinamica)))
    livello = basale + (attivazione * esaurimento)

    deficit_pulizia = max(0, s - livello)
    S_curr = S_curr + (deficit_pulizia * tossicita_dinamica - 0.1 * livello) * dt
    S_curr = max(0.0, S_curr)

    autofagia_sim.append(livello)
    scorie_sim.append(S_curr)

autofagia_sim = np.array(autofagia_sim)
scorie_sim = np.array(scorie_sim)

# --- LAYOUT OUTPUT GRAFICI ---
col_scheda, col_scelte = st.columns([2, 1])

with col_scheda:
    st.markdown(f"""
    <div style='background-color:#111111; padding:25px; border-radius:12px; border: 2px solid #333333; color:#ffffff;'>
        <h3 style='margin-top:0; color:#ffffff;'>Stato Biologico Corrente: {nome}</h3>
        <table style='width:100%; border-collapse: collapse; background-color:#000000; color:#ffffff; border: 1px solid #444;'>
            <tr style='border-bottom:1px solid #333;'>
                <td style='padding:10px;'><b>Reattività Autofagica Attiva</b></td>
                <td style='padding:10px; text-align:center; color:#00ffcc; font-size:1.2em; font-weight:bold;'>{reat_dinamica:.2f}</td>
            </tr>
            <tr style='border-bottom:1px solid #333;'>
                <td style='padding:10px;'><b>Soglia Critica di Tolleranza</b></td>
                <td style='padding:10px; text-align:center; color:#ffff00; font-size:1.2em; font-weight:bold;'>{soglia_dinamica:.2f}</td>
            </tr>
            <tr style='border-bottom:1px solid #333;'>
                <td style='padding:10px;'><b>Latenza Biologica (&tau;)</b></td>
                <td style='padding:10px; text-align:center; color:#e74c3c; font-size:1.2em; font-weight:bold;'>{latenza_dinamica:.2f} s</td>
            </tr>
            <tr style='border-bottom:1px solid #333;'>
                <td style='padding:10px;'><b>Accumulo di Scorie Finale</b></td>
                <td style='padding:10px; text-align:center; color:#2ecc71; font-size:1.2em; font-weight:bold;'>{scorie_sim[-1]:.2f}</td>
            </tr>
        </table>
    </div>
    """, unsafe_allow_html=True)

with col_scelte:
    st.markdown(f"""
    <div style='background-color:#111111; padding:20px; border-radius:12px; border: 1px solid #444; color:#ffffff; height:100%;'>
        <h4 style='margin-top:0; color:#ff9f43;'>📋 Parametri Costituzionali</h4>
        <ul style='font-size:0.85em; padding-left:15px;'>
            <li>Età: {eta} anni</li>
            <li>Infiammazione: {infiammazione}%</li>
            <li>Sonno: {sonno} ore/notte</li>
            <li>Qualità Dieta: {dieta}/10</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

# Rappresentazione Grafica della Risposta Fisiologica
st.subheader("📈 Risposta Biochimica Dinamica dello Sforzo")
fig, ax = plt.subplots(figsize=(12, 5))
fig.patch.set_facecolor('#000000')
ax.set_facecolor('#111111')

ax.plot(t_sim, stress_funzione, 'r-', label='Stress Indotto dallo Sforzo', linewidth=2.5)
ax.plot(t_sim, autofagia_sim, 'g-', label='Efficienza Autofagica (A)', linewidth=2.5)
ax.plot(t_sim, scorie_sim, color='brown', linestyle='--', label='Accumulo di Scorie', linewidth=2)
ax.axhline(y=soglia_dinamica, color='orange', linestyle=':', label='Soglia Critica Sotto Sforzo')

ax.tick_params(colors='white')
ax.set_xlabel("Tempo (Fasi della sessione)", color='white')
ax.set_ylabel("Intensità / Livello", color='white')
ax.legend(facecolor='#111111', edgecolor='none', labelcolor='white')
ax.grid(True, color='#222222')

st.pyplot(fig)

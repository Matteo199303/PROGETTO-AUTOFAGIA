import streamlit as st
import numpy as np
import matplotlib.pyplot as plt

# Configurazione iniziale della pagina Streamlit
st.set_page_config(page_title="Pannello HR: Ottimizzazione K", layout="wide")

# Applicazione di uno stile CSS scuro ad alto contrasto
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

st.title("🧠 Pannello Decisionale HR: Ottimizzazione Potenziale & Autofagia")
st.markdown("Inserisci le metriche biologiche e comportamentali del collaboratore per calcolare l'intensità di stimolazione ottimale $K$, stimare i tempi di burnout biologico ed evitare il sovraccarico.")

# Menu laterale di input per l'utente
st.sidebar.header("👤 Dati del Collaboratore")
nome = st.sidebar.text_input("Nome Collaboratore", "Dott. Rossi")
eta = st.sidebar.slider("Età Anagrafica", 18, 75, 35)
riserva_genica = st.sidebar.slider("Riserva Genica (%)", 10, 100, 75)

st.sidebar.header("🧬 Parametri Comportamentali")
sonno = st.sidebar.slider("Ore Sonno/Notte", 4.0, 10.0, 7.5, 0.5)
sport = st.sidebar.slider("Sport (Minuti/Settimana)", 0, 450, 150, 30)
dieta = st.sidebar.slider("Qualità Dieta (1-10)", 1, 10, 8)
infiammazione = st.sidebar.slider("Stato Infiammatorio (%)", 0, 100, 20)

# --- MOTORE DI CALCOLO FISIOLOGICO CON PARAMETRI INDIRETTI ---
t_hr = np.linspace(0, 100, 500)
dt_hr = t_hr[1] - t_hr[0]
stress_base_hr = 1.0 / (1 + np.exp(-0.15 * (t_hr - 30)))

# Calcolo parametri biochimici indiretti (MAPPING DIRETTI)
basale = max(0.1, (sonno - 4) * 0.3) if sonno >= 4 else 0.1
basale = max(0.2, basale - (eta * 0.015))
tossicita = max(0.01, 0.15 - (dieta * 0.011) + (eta * 0.0005))
reat = 0.2 + (riserva_genica * 0.01) + (sport / 600.0)
soglia = 4.0 + (riserva_genica * 0.03) + (sport / 100.0) * 0.8
soglia = max(2.0, soglia - (infiammazione * 0.02))
latenza = max(0.5, 1.0 + (infiammazione * 0.05) - (sport * 0.002))

def simula_performance_hr(K):
    stress_K = K * 8 * stress_base_hr
    autofagia = []
    scorie = []
    S_curr = 0.0
    for i, s in enumerate(stress_K):
        idx_ritardato = max(0, i - int(latenza / dt_hr))
        stress_percepito = stress_K[idx_ritardato]
        attivazione = reat * stress_percepito
        esaurimento = 1.0 / (1 + np.exp(2 * ((s + S_curr * 0.5) - soglia)))
        livello = basale + (attivazione * esaurimento)
        deficit_pulizia = max(0, s - livello)
        S_curr = S_curr + (deficit_pulizia * tossicita - 0.1 * livello) * dt_hr
        S_curr = max(0.0, S_curr)
        autofagia.append(livello)
        scorie.append(S_curr)
    autofagia = np.array(autofagia)
    scorie = np.array(scorie)
    performance_temporale = stress_K * np.exp(-0.5 * scorie)
    performance_integrata = np.sum((performance_temporale[:-1] + performance_temporale[1:]) / 2) * dt_hr
    return performance_integrata, stress_K, autofagia, scorie

def predirre_burnout_lungo_termine(K_opt, basale, reat, soglia, latenza, tossicita, mesi=6):
    giorni = mesi * 30
    scorie_giornaliere = []
    S_accumulata = 0.0
    stress_giornaliero = K_opt * 5.0

    for g in range(giorni):
        esaurimento = 1.0 / (1 + np.exp(2 * ((stress_giornaliero + S_accumulata * 0.3) - soglia)))
        autofagia_attiva = basale + (reat * stress_giornaliero * esaurimento)
        deficit = max(0, stress_giornaliero - autofagia_attiva)
        S_accumulata = S_accumulata + (deficit * tossicita - 0.15 * autofagia_attiva)
        S_accumulata = max(0.0, S_accumulata)
        scorie_giornaliere.append(S_accumulata)

    scorie_giornaliere = np.array(scorie_giornaliere)
    giorni_al_burnout = np.where(scorie_giornaliere >= 10.0)[0]
    if len(giorni_al_burnout) > 0:
        tempo_burnout_mesi = giorni_al_burnout[0] / 30.0
    else:
        tempo_burnout_mesi = np.inf

    return tempo_burnout_mesi, scorie_giornaliere

# Ricerca del valore K ottimale
K_values = np.linspace(0.1, 2.5, 80)
performance_results = [simula_performance_hr(K)[0] for K in K_values]
idx_ottimo = np.argmax(performance_results)
K_ottimo = K_values[idx_ottimo]
max_perf = performance_results[idx_ottimo]

# Simulazione con parametri ottimizzati
_, stress_opt, autofagia_opt, scorie_opt = simula_performance_hr(K_ottimo)
final_scorie = scorie_opt[-1]
sostenibilita = 100 * np.exp(-0.2 * final_scorie)

# Previsione Burnout a lungo termine (6 Mesi)
tempo_burnout, traiettoria_scorie = predirre_burnout_lungo_termine(K_ottimo, basale, reat, soglia, latenza, tossicita, mesi=6)
tempo_burnout_str = f"{tempo_burnout:.1f} Mesi" if tempo_burnout != np.inf else "Nessun Rischio Rilevato"

# Classificazione HR basata sui parametri finali
if tempo_burnout == np.inf:
    prognosi = "Sistema Stabile a lungo termine (Sostenibilità Eccellente)"
    col_prog = "#2ecc71"
elif tempo_burnout > 3.0:
    prognosi = f"Rischio Burnout a Medio Termine (~{tempo_burnout:.1f} Mesi)"
    col_prog = "#f39c12"
else:
    prognosi = f"Rischio Burnout Imminente a Breve Termine (< {tempo_burnout:.1f} Mesi)"
    col_prog = "#e74c3c"

if K_ottimo >= 1.2 and final_scorie < 1.0 and tempo_burnout == np.inf:
    classe = "Fuoriclasse Altamente Sostenibile (High Performer)"
    colore = "#2ecc71"
    desc = "L'individuo mostra una tolleranza allo stress eccellente con meccanismi di recupero cellulare ottimali. Adatto a ruoli ad alta pressione."
elif K_ottimo >= 0.8 and final_scorie < 2.0 and tempo_burnout > 4.0:
    classe = "Professionista Solido (Balanced Performer)"
    colore = "#3498db"
    desc = "Ottimo bilanciamento tra produttività e recupero. Performance costante nel tempo."
elif final_scorie >= 4.0 or tempo_burnout <= 3.0:
    classe = "Profilo a Rischio Esaurimento (High Burnout Risk)"
    colore = "#e74c3c"
    desc = "Soglia biologica compromessa o insufficiente riposo. Si raccomanda un intervento sul carico di lavoro."
else:
    classe = "Profilo Conservativo (Low Activation)"
    colore = "#f39c12"
    desc = "L'individuo lavora stabilmente all'interno della propria zona di comfort biologica."

# Layout in due colonne principali
col_scheda, col_scelte = st.columns([2, 1])

with col_scheda:
    # Tabella KPI principale
    st.markdown(f"""
    <div style='background-color:#111111; padding:25px; border-radius:12px; border: 2px solid #333333; color:#ffffff;'>
        <h2 style='margin-top:0; color:#ffffff;'>Scheda Valutazione Potenziale: {nome}</h2>
        <p style='font-size:1.15em;'><strong>Classe di Performance:</strong> <span style='color:{colore}; font-weight:bold; text-transform:uppercase;'>{classe}</span></p>
        <p style='color:#cccccc; font-style:italic;'><strong>Descrizione Clinico-Attitudinale:</strong> {desc}</p>
        <p style='font-size:1.1em; margin-bottom: 20px;'><strong>Prognosi a Lungo Termine (6 Mesi):</strong> <span style='color:{col_prog}; font-weight:bold;'>{prognosi}</span></p>
        <table style='width:100%; border-collapse: collapse; background-color:#000000; color:#ffffff; border: 1px solid #444;'>
            <tr style='border-bottom:1px solid #333;'>
                <td style='padding:10px;'><b>Moltiplicatore Ottimale (K)</b></td>
                <td style='padding:10px; text-align:center; color:#00ffcc; font-size:1.2em; font-weight:bold;'>{K_ottimo:.2f}</td>
            </tr>
            <tr style='border-bottom:1px solid #333;'>
                <td style='padding:10px;'><b>Punteggio Produttività Integrata</b></td>
                <td style='padding:10px; text-align:center; color:#ffff00; font-size:1.2em; font-weight:bold;'>{max_perf:.1f}</td>
            </tr>
            <tr style='border-bottom:1px solid #333;'>
                <td style='padding:10px;'><b>Tempo al Burnout Clinico</b></td>
                <td style='padding:10px; text-align:center; color:{col_prog}; font-size:1.2em; font-weight:bold;'>{tempo_burnout_str}</td>
            </tr>
            <tr style='border-bottom:1px solid #333;'>
                <td style='padding:10px;'><b>Indice Sostenibilità Biologica</b></td>
                <td style='padding:10px; text-align:center; color:#00ff00; font-size:1.2em; font-weight:bold;'>{sostenibilita:.1f}%</td>
            </tr>
        </table>
    </div>
    """, unsafe_allow_html=True)

with col_scelte:
    # MAPPING DEI PARAMETRI DIRETTI VS INDIRETTI
    st.markdown(f"""
    <div style='background-color:#111111; padding:20px; border-radius:12px; border: 1px solid #444; color:#ffffff; height:100%;'>
        <h4 style='margin-top:0; color:#ff9f43;'>📋 Parametri Indiretti (Comportamentali)</h4>
        <ul style='font-size:0.85em; padding-left:15px;'>
            <li>Età: {eta} anni</li>
            <li>Infiammazione: {infiammazione}%</li>
            <li>Sonno: {sonno} ore/notte</li>
            <li>Attività Fisica: {sport} min/sett</li>
            <li>Qualità Dieta: {dieta}/10</li>
        </ul>
        <h4 style='color:#00ffcc;'>🧬 Parametri Diretti (Biologici)</h4>
        <ul style='font-size:0.85em; padding-left:15px;'>
            <li>Autofagia Basale (A_basale): <b>{basale:.2f}</b></li>
            <li>Reattività (reat): <b>{reat:.2f}</b></li>
            <li>Soglia Critica: <b>{soglia:.2f}</b></li>
            <li>Latenza (&tau;): <b>{latenza:.2f}</b></li>
            <li>Tossicità (&alpha;): <b>{tossicita:.3f}</b></li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

# Rappresentazioni grafiche della simulazione (Layout 2x2)
col_grafici_sinistra, col_grafici_destra = st.columns(2)

with col_grafici_sinistra:
    # Grafico 1: Ottimizzazione K
    fig1, ax1 = plt.subplots(figsize=(6, 4.2))
    fig1.patch.set_facecolor('#000000')
    ax1.set_facecolor('#111111')
    ax1.plot(K_values, performance_results, color='#9b59b6', linewidth=2.5, label='Performance Cognitiva')
    ax1.axvline(x=K_ottimo, color='gold', linestyle='--', label=f'Ottimo K={K_ottimo:.2f}')
    ax1.scatter(K_ottimo, max_perf, color='red', s=100, zorder=5)
    ax1.tick_params(colors='white')
    ax1.set_title("Ottimizzazione Produttività", color='white')
    ax1.set_xlabel("Moltiplicatore di Carico (K)", color='white')
    ax1.set_ylabel("Performance Globale", color='white')
    ax1.legend(facecolor='#111111', edgecolor='none', labelcolor='white')
    ax1.grid(True, color='#222222')
    st.pyplot(fig1)

    # Grafico 3: Relazione Intensità Lavoro vs Autofagia
    fig3, ax3 = plt.subplots(figsize=(6, 4.2))
    fig3.patch.set_facecolor('#000000')
    ax3.set_facecolor('#111111')
    avg_autophagy_per_K = [np.mean(simula_performance_hr(K)[2]) for K in K_values]
    ax3.plot(K_values * 8, avg_autophagy_per_K, color='#1abc9c', linewidth=2.5, label='Flusso Autofagico Medio')
    ax3.scatter(K_ottimo * 8, np.mean(autofagia_opt), color='gold', s=100, zorder=5, label='Punto di Ottimo K')
    ax3.tick_params(colors='white')
    ax3.set_title("Intensità Lavoro vs Flusso Autofagico", color='white')
    ax3.set_xlabel("Intensità del Lavoro (Stress N)", color='white')
    ax3.set_ylabel("Livello di Autofagia (A)", color='white')
    ax3.legend(facecolor='#111111', edgecolor='none', labelcolor='white')
    ax3.grid(True, color='#222222')
    st.pyplot(fig3)

with col_grafici_destra:
    # Grafico 2: Dinamica Temporale dei Flussi
    fig2, ax2 = plt.subplots(figsize=(6, 4.2))
    fig2.patch.set_facecolor('#000000')
    ax2.set_facecolor('#111111')
    ax2.plot(t_hr, K_ottimo * 8 * stress_base_hr, 'r-', label='Stress Applicato')
    ax2.plot(t_hr, autofagia_opt, 'g-', label='Autofagia Attiva (A)')
    ax2.plot(t_hr, scorie_opt, color='brown', linestyle='--', label='Scorie (Danno)')
    ax2.axhline(y=soglia, color='orange', linestyle=':', label='Soglia Critica')
    ax2.tick_params(colors='white')
    ax2.set_title("Dinamica Fisiologica nel Tempo (K Ottimale)", color='white')
    ax2.legend(facecolor='#111111', edgecolor='none', labelcolor='white')
    ax2.grid(True, color='#222222')
    st.pyplot(fig2)

    # Grafico 4: Previsione del Burnout a Lungo Termine
    fig4, ax4 = plt.subplots(figsize=(6, 4.2))
    fig4.patch.set_facecolor('#000000')
    ax4.set_facecolor('#111111')
    t_lt = np.linspace(0, 6, len(traiettoria_scorie))
    ax4.plot(t_lt, traiettoria_scorie, color='brown', linewidth=2.5, label='Accumulo Scorie (Danno)')
    ax4.axhline(y=10.0, color='red', linestyle=':', label='Soglia Clinica Burnout')
    if tempo_burnout != np.inf:
        ax4.axvline(x=tempo_burnout, color='#e74c3c', linestyle='--', label=f'Collasso a {tempo_burnout:.1f} mesi')
        ax4.scatter(tempo_burnout, 10.0, color='red', s=100, zorder=6)
    ax4.tick_params(colors='white')
    ax4.set_title("Previsione Burnout a Lungo Termine (6 Mesi)", color='white')
    ax4.set_xlabel("Tempo (Mesi)", color='white')
    ax4.set_ylabel("Scorie Accumulate", color='white')
    ax4.legend(facecolor='#111111', edgecolor='none', labelcolor='white')
    ax4.grid(True, color='#222222')
    st.pyplot(fig4)

# --- GUIDA ED INTERPRETAZIONE DEI PARAMETRI ---
st.markdown("--- ")
st.header("📖 Conseguenze Biologiche delle Abitudini Comportamentali")

col_desc1, col_desc2 = st.columns(2)

with col_desc1:
    st.subheader("🏃‍♂️ Impatto dei Parametri Personali")
    st.markdown("""
    * **Età Anagrafica & Stato Infiammatorio (%):** Regolano la vulnerabilità cellulare di base, riducendo l'autofagia basale, incrementando il tasso di tossicità delle scorie ($\\alpha$) e aumentando la latenza di risposta biologica ($\\tau$). Una forte infiammazione sposta verso destra e appiattisce la curva di risposta dell'autofagia (Grafico 2), inducendo accumulo tossico prematuro.
    * **Ore di Sonno / Notte:** È la principale macro-variabile che governa l'**Autofagia Basale** ($A_{basale}$). Il riposo notturno insufficiente abbassa drasticamente la linea verde di partenza (Grafico 2). Questo si traduce in una ridotta capacità di smaltimento e in un crollo drastico del tempo necessario per raggiungere il burnout (Grafico 4).
    """)

with col_desc2:
    st.subheader("🍏 Impatto dello Stile di Vita")
    st.markdown("""
    * **Sport ed Attività Fisica (Min/Sett):** Ha un impatto formidabile sulla **Soglia Critica** e sulla **Reattività Cellulare** ($reat$). Potenzia l'efficienza lisosomiale, consentendo alla cellula di sopportare carichi metabolici maggiori prima della saturazione. Graficamente sposta il picco della curva di produttività (Grafico 1) verso destra, espandendo la zona sicura per alti valori di $K$.
    * **Qualità della Dieta (1-10):** Agisce sulla produzione di scorie metaboliche riducendone la tossicità intrinseca ($\\alpha$). Una dieta non equilibrata causa un incremento della pendenza della traiettoria del danno a lungo termine (Grafico 4), portando all'esaurimento anche con un moderato moltiplicatore di stress.
    """)

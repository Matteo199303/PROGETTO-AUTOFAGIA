import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# Configurazione iniziale della pagina Streamlit
st.set_page_config(page_title="Pannello HR: Bio-Simulatore di Sforzo e Flow", layout="wide")

# Applicazione di uno stile CSS scuro
st.markdown("""
    <style>
    .reportview-container, .main {
        background-color: #000000 !important;
        color: #ffffff !important;
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.8rem;
        font-weight: bold;
    }
    </style>
""", unsafe_allow_html=True)

st.title("🧠 Simulatore Clinico Live: Sforzo Fisico, Stato di Flow e Dinamica dell'Autofagia")
st.markdown("Regola i tuoi parametri costituzionali e comportamentali nella sidebar per esplorare in tempo reale le risposte del sistema biologico e la propensione neuronale al Flow.")

# --- SIDEBAR PER PARAMETRI COSTITUZIONALI E STILE DI VITA ---
st.sidebar.header("👤 Profilo Costituzionale")
nome = st.sidebar.text_input("Nome Collaboratore", "Dott. Rossi")
eta = st.sidebar.slider("Età Anagrafica", 18, 75, 35)
riserva_genica = st.sidebar.slider("Riserva Genica (%)", 10, 100, 75)

st.sidebar.header("⚙️ Stile di Vita di Base")
sonno = st.sidebar.slider("Ore Sonno/Notte", 4.0, 10.0, 7.5, 0.5)
dieta = st.sidebar.slider("Qualità Dieta (1-10)", 1, 10, 8)
infiammazione = st.sidebar.slider("Stato Infiammatorio (%)", 0, 100, 20)

# --- PANNELLO LIVE RUNTIME SULLO SFORZO FISICO ---
st.subheader("🏃‍♂️ Pannello di Controllo Sforzo Fisico in Tempo Reale")
col_control1, col_control2 = st.columns(2)

with col_control1:
    sforzo_attivo = st.slider("Intensità Sforzo Corrente (Sport Live)", 0.0, 10.0, 5.0, 0.1, help="Simula lo sforzo istantaneo applicato al sistema biologico per valutarne la risposta adattiva.")

# --- MOTORE DI CALCOLO DEL MAPPING FISIOLOGICO ---
basale = max(0.1, (sonno - 4) * 0.3) if sonno >= 4 else 0.1
basale = max(0.2, basale - (eta * 0.015))

# Lo sforzo attivo (sport live) modifica temporaneamente la reattività e la soglia cellulare per ormesi
reat_dinamica = 0.2 + (riserva_genica * 0.01) + (sforzo_attivo * 0.08)
soglia_dinamica = 4.0 + (riserva_genica * 0.03) + (sforzo_attivo * 0.25)
soglia_dinamica = max(2.0, soglia_dinamica - (infiammazione * 0.02))

# La latenza si riduce sotto sforzo controllato
latenza_dinamica = max(0.5, 1.0 + (infiammazione * 0.05) - (sforzo_attivo * 0.04))
tossicita_dinamica = max(0.01, 0.15 - (dieta * 0.011) + (eta * 0.0005))

with col_control2:
    st.markdown(f"""
    <div style='background-color:#111111; padding:15px; border-radius:8px; border:1px solid #444;'>
        <h4 style='margin:0; color:#00ffcc;'>🧬 Stato d'Integrità Molecolare Istantanea</h4>
        <p style='margin:5px 0 0 0; font-size:1.1em;'>
            Sforzo Attivo: <b>{sforzo_attivo:.1f}/10</b> | Tossicità Stimata: <b>{tossicita_dinamica:.3f}</b>
        </p>
    </div>
    """, unsafe_allow_html=True)

# --- SCANSIONE E SIMULAZIONE DEI RISULTATI DINAMICI (K OPT) ---
t_sim = np.linspace(0, 100, 500)
dt = t_sim[1] - t_sim[0]

def simula_flusso_hr(K, basale, reat, soglia, latenza, tossicita, delta=0.5):
    stress_K = K * 8 * (1.0 / (1 + np.exp(-0.15 * (t_sim - 30))))
    autofagia = []
    scorie = []
    S_curr = 0.0
    for i, s in enumerate(stress_K):
        idx_ritardato = max(0, i - int(latenza / dt))
        stress_percepito = stress_K[idx_ritardato]
        attivazione = reat * stress_percepito
        esaurimento = 1.0 / (1 + np.exp(2 * ((s + S_curr * 0.5) - soglia)))
        livello = basale + (attivazione * esaurimento)
        deficit_pulizia = max(0, s - livello)
        S_curr = S_curr + (deficit_pulizia * tossicita - 0.1 * livello) * dt
        S_curr = max(0.0, S_curr)
        autofagia.append(livello)
        scorie.append(S_curr)
    autofagia = np.array(autofagia)
    scorie = np.array(scorie)
    performance_temporale = stress_K * np.exp(-delta * scorie)
    performance_integrata = np.sum((performance_temporale[:-1] + performance_temporale[1:]) / 2) * dt
    return performance_integrata, stress_K, autofagia, scorie

def simula_proiezione_6mesi(K_opt, basale, reat, soglia, latenza, tossicita):
    giorni = 180
    scorie_giornaliere = []
    S_accumulata = 0.0
    stress_g = K_opt * 5.0
    for g in range(giorni):
        esaurimento = 1.0 / (1 + np.exp(2 * ((stress_g + S_accumulata * 0.3) - soglia)))
        autofagia_attiva = basale + (reat * stress_g * esaurimento)
        deficit = max(0, stress_g - autofagia_attiva)
        S_accumulata = S_accumulata + (deficit * tossicita - 0.15 * autofagia_attiva)
        S_accumulata = max(0.0, S_accumulata)
        scorie_giornaliere.append(S_accumulata)
    scorie_giornaliere = np.array(scorie_giornaliere)
    giorni_al_burnout = np.where(scorie_giornaliere >= 10.0)[0]
    tempo_burnout = giorni_al_burnout[0] / 30.0 if len(giorni_al_burnout) > 0 else np.inf
    return tempo_burnout, scorie_giornaliere

# Ricerca del parametro K ottimale sulla base delle condizioni fisiologiche dell'operatore
K_values = np.linspace(0.1, 2.5, 80)
performance_results = []
for K in K_values:
    perf, _, _, _ = simula_flusso_hr(K, basale, reat_dinamica, soglia_dinamica, latenza_dinamica, tossicita_dinamica)
    performance_results.append(perf)

performance_results = np.array(performance_results)
idx_ottimo = np.argmax(performance_results)
K_ottimo = K_values[idx_ottimo]
max_perf = performance_results[idx_ottimo]

# Simulazione con K ottimale
_, stress_opt, autofagia_opt, scorie_opt = simula_flusso_hr(
    K_ottimo, basale, reat_dinamica, soglia_dinamica, latenza_dinamica, tossicita_dinamica
)
final_scorie = scorie_opt[-1]
tempo_burnout, traiettoria_scorie = simula_proiezione_6mesi(
    K_ottimo, basale, reat_dinamica, soglia_dinamica, latenza_dinamica, tossicita_dinamica
)

# --- CLASSIFICAZIONE E REPORT DI SOSTENIBILITA' ---
indice_sostenibilita = 100 * np.exp(-0.2 * final_scorie)
tempo_burnout_str = f"{tempo_burnout:.1f} Mesi" if tempo_burnout != np.inf else "Nessun Rischio Rilevato"

if tempo_burnout == np.inf:
    classe = "Fuoriclasse Sostenibile (High Performer / Low Burnout Risk)"
    colore_classe = "#2ecc71"
    descrizione = "L'individuo mostra una tolleranza allo stress eccellente con meccanismi di recupero cellulare ottimali. Adatto a ruoli di leadership e alta pressione."
elif tempo_burnout > 3.0:
    classe = "Professionista Solido (Balanced Performer)"
    colore_classe = "#3498db"
    descrizione = "Ottimo bilanciamento tra produttività e recupero. Performance costante nel tempo con rischio di burnout moderato solo sotto carichi prolungati."
else:
    classe = "Profilo a Rischio Esaurimento Cronico (High Burnout Risk)"
    colore_classe = "#e74c3c"
    descrizione = "La soglia biologica è bassa o i tempi di recupero sono compromessi (infiammazione o carenza di sonno). Si raccomanda un intervento sul carico di lavoro."

# Layout in due colonne principali per la Dashboard
col_dash1, col_dash2 = st.columns([2, 1])

with col_dash1:
    st.markdown(f"""
    <div style='background-color:#111111; padding:20px; border-radius:12px; border: 2px solid #333333; color:#ffffff;'>
        <h3 style='margin-top:0; color:#ffffff; border-bottom:1px solid #444; padding-bottom:8px;'>
            Scheda Valutazione Clinico-HR: {nome}
        </h3>
        <p style='font-size:1.15em; margin-bottom:5px;'>
            <strong>Classe di Performance:</strong> <span style='color:{colore_classe}; font-weight:bold;'>{classe}</span>
        </p>
        <p style='color:#cccccc; font-style:italic; font-size:0.95em; margin-bottom:15px;'>
            <b>Descrizione Clinico-Attitudinale:</b> {descrizione}
        </p>
        <table style='width:100%; border-collapse: collapse; background-color:#000000; color:#ffffff; border: 1px solid #333;'>
            <tr style='border-bottom:1px solid #333; background-color:#1c1c1c;'>
                <td style='padding:10px;'><b>Indicatore HR (KPI)</b></td>
                <td style='padding:10px; text-align:center;'><b>Valore Calcolato</b></td>
                <td style='padding:10px; color:#aaa;'><b>Significato Biochimico</b></td>
            </tr>
            <tr style='border-bottom:1px solid #222;'>
                <td style='padding:10px;'><b>Moltiplicatore Ottimale (K)</b></td>
                <td style='padding:10px; text-align:center; color:#00ffcc; font-weight:bold;'>{K_ottimo:.2f}</td>
                <td style='padding:10px; font-size:0.85em;'>Carico lavorativo ideale per massimizzare l'output ormetico.</td>
            </tr>
            <tr style='border-bottom:1px solid #222;'>
                <td style='padding:10px;'><b>Punteggio Performance Totale</b></td>
                <td style='padding:10px; text-align:center; color:#ffff00; font-weight:bold;'>{max_perf:.1f}</td>
                <td style='padding:10px; font-size:0.85em;'>Energia cognitiva utile sprigionata senza indurre degenerazione.</td>
            </tr>
            <tr style='border-bottom:1px solid #222;'>
                <td style='padding:10px;'><b>Sostenibilità Biologica</b></td>
                <td style='padding:10px; text-align:center; color:#2ecc71; font-weight:bold;'>{indice_sostenibilita:.1f}%</td>
                <td style='padding:10px; font-size:0.85em;'>Indice esponenziale basato sulla rimozione efficace dei metaboliti di scarto.</td>
            </tr>
            <tr style='border-bottom:1px solid #222;'>
                <td style='padding:10px;'><b>Orizzonte di Burnout</b></td>
                <td style='padding:10px; text-align:center; color:{colore_classe}; font-weight:bold;'>{tempo_burnout_str}</td>
                <td style='padding:10px; font-size:0.85em;'>Tempo stimato prima del superamento del plateau tossico.</td>
            </tr>
        </table>
    </div>
    """, unsafe_allow_html=True)

with col_dash2:
    st.markdown(f"""
    <div style='background-color:#111111; padding:20px; border-radius:12px; border: 1px solid #444; color:#ffffff; height:100%;'>
        <h4 style='margin-top:0; color:#ff9f43; border-bottom:1px solid #444; padding-bottom:5px;'>🧬 Parametri Diretti Attivi</h4>
        <ul style='font-size:0.9em; padding-left:15px; line-height:1.7;'>
            <li>Autofagia Basale: <b>{basale:.2f}</b></li>
            <li>Reattività Organica: <b>{reat_dinamica:.2f}</b></li>
            <li>Soglia di Saturazione: <b>{soglia_dinamica:.2f}</b></li>
            <li>Latenza Biologica: <b>{latenza_dinamica:.2f} s</b></li>
            <li>Tasso Generazione Scorie: <b>{tossicita_dinamica:.3f}</b></li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

# --- RENDERIZZAZIONE SUITE DIAGNOSTICA (4 GRAFICI) ---
st.subheader("📈 Suite Diagnostica della Sostenibilità")
fig, axs = plt.subplots(2, 2, figsize=(16, 10))
fig.patch.set_facecolor('#000000')

for ax_row in axs:
    for ax in ax_row:
        ax.set_facecolor('#050505')
        ax.tick_params(colors='white')
        ax.grid(True, color='#222222', linestyle=':')

# 1. Grafico Ottimizzazione K
axs[0, 0].plot(K_values, performance_results, color='purple', linewidth=2.5, label='Curva di Efficienza Cognitiva')
axs[0, 0].axvline(x=K_ottimo, color='gold', linestyle='--', linewidth=2, label=f'Ottimo K={K_ottimo:.2f}')
axs[0, 0].scatter(K_ottimo, max_perf, color='red', s=100, zorder=5)
axs[0, 0].set_title(f"Ottimizzazione Produttività per {nome}", color='white')
axs[0, 0].set_xlabel("Moltiplicatore di Stress (K)", color='white')
axs[0, 0].set_ylabel("Performance Totale (U.A.)", color='white')
axs[0, 0].legend(labelcolor='white', facecolor='#111111')

# 2. Grafico Dinamica Temporale Interna
axs[0, 1].plot(t_sim, stress_opt, 'r-', label='Stress Ottimizzato', linewidth=2)
axs[0, 1].plot(t_sim, autofagia_opt, 'g-', label='Efficienza Autofagica (A)', linewidth=2)
axs[0, 1].plot(t_sim, scorie_opt, 'brown', linestyle='--', label='Livello Scorie (Danno)', linewidth=2)
axs[0, 1].axhline(y=soglia_dinamica, color='orange', linestyle=':', label=f'Soglia Critica ({soglia_dinamica:.2f})')
axs[0, 1].set_title("Integrità Fisiologica Temporale", color='white')
axs[0, 1].set_xlabel("Tempo (Fasi della giornata)", color='white')
axs[0, 1].set_ylabel("Valore Fisiologico", color='white')
axs[0, 1].legend(labelcolor='white', facecolor='#111111')

# 3. Relazione Intensità vs Autofagia
avg_autophagy_per_K = []
for K_val in K_values:
    _, _, auto_curve, _ = simula_flusso_hr(K_val, basale, reat_dinamica, soglia_dinamica, latenza_dinamica, tossicita_dinamica)
    avg_autophagy_per_K.append(np.mean(auto_curve))
axs[1, 0].plot(K_values * 8, avg_autophagy_per_K, color='#1abc9c', linewidth=2.5, label='Flusso Autofagico Medio')
axs[1, 0].scatter(K_ottimo * 8, np.mean(autofagia_opt), color='gold', s=120, zorder=5, label='K Ottimale')
axs[1, 0].set_title("Relazione Intensità Lavoro vs Autofagia", color='white')
axs[1, 0].set_xlabel("Intensità del Lavoro (Stress N)", color='white')
axs[1, 0].set_ylabel("Livello di Autofagia (A)", color='white')
axs[1, 0].legend(labelcolor='white', facecolor='#111111')

# 4. Proiezione Burnout Lungo Termine
t_lungo_termine = np.linspace(0, 6, len(traiettoria_scorie))
axs[1, 1].plot(t_lungo_termine, traiettoria_scorie, color='brown', linewidth=2.5, label='Traiettoria Scorie')
axs[1, 1].axhline(y=10.0, color='red', linestyle=':', linewidth=2.5, label='Soglia Burnout Clinico')
if tempo_burnout != np.inf:
    axs[1, 1].axvline(x=tempo_burnout, color='#e74c3c', linestyle='--', label=f'Burnout a {tempo_burnout:.1f} Mesi')
    axs[1, 1].scatter(tempo_burnout, 10.0, color='red', s=120, zorder=6)
axs[1, 1].set_title("Previsione Burnout a Lungo Termine (6 Mesi)", color='white')
axs[1, 1].set_xlabel("Tempo (Mesi)", color='white')
axs[1, 1].set_ylabel("Scorie Accumulate (Danno)", color='white')
axs[1, 1].legend(labelcolor='white', facecolor='#111111')

plt.tight_layout()
st.pyplot(fig)

# --- SEZIONE: NEUROBIOLOGIA E STATO DI FLOW ---
st.markdown("---")
st.header("🧠 Neurobiologia dello Stato di Flow e Impatto sui Parametri Cellulari")
st.markdown("""
Lo **Stato di Flow** rappresenta una straordinaria ed efficiente **riorganizzazione coordinata dell'attività neurale**.
La risonanza magnetica funzionale (fMRI) e gli elettroencefalogrammi (EEG) svelano una firma biochimica ed elettrica precisa, che possiamo mappare direttamente sulle equazioni del nostro bio-simulatore cellulare:
""")

col_flow1, col_flow2 = st.columns(2)

with col_flow1:
    st.markdown("""
    ### 🔍 Meccanismi di Riorganizzazione Neurale

    *   **Ipofrontalità Transitoria:**
        Si registra una temporanea e selettiva disattivazione della **corteccia prefrontale (PFC)**. Questo spegne l'autocritica conscia, l'iper-analisi e la percezione del tempo.
    *   **Sincronia Inter-Rete (DMN, CEN, SN):**
        Nel flow si assiste alla soppressione del *Default Mode Network* (DMN) in favore del *Central Executive Network* (CEN).
    *   **Transizione Spettrale delle Onde Cerebrali:**
        Le oscillazioni si sintonizzano sulle frequenze **Alfa** (8-12 Hz) e **Theta** (4-8 Hz), abbandonando il ritmo caotico **Beta** o **Gamma** correlato a ansia e rimuginio.
    """)

with col_flow2:
    st.markdown("""
    ### 🔗 Nessi Logici e Variazioni Parametriche nel Simulatore

    *   **Abbattimento della Latenza Biologica ($\\tau \\to 0.5$ s):**
        L'eliminazione dei filtri autocritici prefrontali riduce i tempi di elaborazione cellulare.
    *   **Innalzamento della Soglia di Tolleranza:**
        Endorfine e dopamina stabilizzano l'efficienza lisosomiale, alzando il tetto critico del burnout.
    *   **Riduzione del Tasso di Tossicità ($\\alpha$):**
        La riduzione del rumore e del rimuginio riduce la produzione di specie reattive dell'ossigeno (ROS) e di detriti metabolici.
    """)

# --- INTERFACCIA: SIMULATORE ONDE CEREBRALI E PARAMETRO K CONNESSO ---
st.markdown("---")
st.subheader("⚡ Simulatore Dinamico: Onde Cerebrali e Rimodellamento dell'Autofagia")
st.markdown(f"""
Questo modulo simula l'impatto dello spettro delle onde cerebrali dominanti sulle risposte biochimiche cellulari dell'operatore.
Il simulatore **è ora direttamente collegato alle condizioni fisiologiche correnti dell'operatore** utilizzando il moltiplicatore di stress ottimizzato calcolato: **K = {K_ottimo:.2f}**.
""")

# Selettore Onde Cerebrali Dominanti
onda_selezionata = st.selectbox(
    "Seleziona lo Stato Elettroencefalografico (Onda Cerebrale Dominante):",
    ["Beta (Analitica/Stress) [12-30 Hz]",
     "Gamma (Iper-focus/Rimuginio) [30-100 Hz]",
     "Alfa (Rilassamento/Flow) [8-12 Hz]",
     "Theta (Meditazione profonda/Creatività) [4-8 Hz]"]
)

# Logica di alterazione dei parametri in base all'onda cerebrale dominandone l'omeostasi cellulare
if "Beta" in onda_selezionata:
    mod_soglia = -1.0
    mod_latenza = 0.5
    mod_tossicita = 0.04
    desc_onda = "L'attivazione Beta cronica è associata a cortisolo elevato. Riduce la tolleranza lisosomiale e aumenta l'accumulo tossico."
elif "Gamma" in onda_selezionata:
    mod_soglia = -1.8
    mod_latenza = 0.9
    mod_tossicita = 0.08
    desc_onda = "Lo stato Gamma disordinato indica rimuginio cognitivo estremo. Accelera drasticamente l'accumulo di scorie cellulari per stress ossidativo."
elif "Alfa" in onda_selezionata:
    mod_soglia = 1.2
    mod_latenza = -0.4
    mod_tossicita = -0.02
    desc_onda = "Stato di Flow. Le onde Alfa sincronizzano gli emisferi, aumentano la soglia di tolleranza cellulare e minimizzano i ROS."
else:
    mod_soglia = 2.0
    mod_latenza = -0.6
    mod_tossicita = -0.03
    desc_onda = "Onde Theta. Massima rigenerazione biologica e attivazione dell'autofagia basale. Riduzione estrema dell'accumulo di scorie."

# Ricalcolo dei parametri perturbati basandosi sull'operatore corrente
soglia_onda = max(1.5, soglia_dinamica + mod_soglia)
latenza_onda = max(0.4, latenza_dinamica + mod_latenza)
tossicita_onda = max(0.005, tossicita_dinamica + mod_tossicita)

st.info(f"**Effetto Fisiologico dell'onda selezionata**: {desc_onda}")

# Simulazione temporale specifica per lo stato d'onda cerebrale basata sul K ottimale dell'operatore
perf_o, stress_o, auto_o, scorie_o = simula_flusso_hr(
    K_ottimo, basale, reat_dinamica, soglia_onda, latenza_onda, tossicita_onda
)

# Grafico Onde Cerebrali vs Autofagia connesso a K ottimale
fig_onda, ax_o = plt.subplots(figsize=(10, 4.5))
fig_onda.patch.set_facecolor('#000000')
ax_o.set_facecolor('#050505')

ax_o.plot(t_sim, stress_o, '#e74c3c', label=f'Stress Ottimo dell\u2019Operatore (K={K_ottimo:.2f})', linewidth=2)
ax_o.plot(t_sim, auto_o, '#2ecc71', label='Autofagia Attiva (A)', linewidth=2)
ax_o.plot(t_sim, scorie_o, '#e67e22', linestyle='--', label='Accumulo di Scorie (S)', linewidth=2)
ax_o.axhline(y=soglia_onda, color='#f1c40f', linestyle=':', label=f'Soglia Ricalcolata ({soglia_onda:.2f})')

ax_o.set_title(f"Dinamica Omeostatica (K={K_ottimo:.2f}) in Stato: {onda_selezionata}", color='white')
ax_o.set_xlabel("Tempo (Fasi Attentive)", color='white')
ax_o.set_ylabel("Intensità del Flusso", color='white')
ax_o.tick_params(colors='white')
ax_o.grid(True, color='#222222', linestyle=':')
ax_o.legend(labelcolor='white', facecolor='#111111')

st.pyplot(fig_onda)

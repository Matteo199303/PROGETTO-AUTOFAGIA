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

# La latenza si riduce sotto sforzo controllato (attivazione del sistema simpatico ed efficienza di conduzione)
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

# Ricerca del parametro K ottimale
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
        <p style='font-size:0.8em; color:#aaa; margin-top:10px;'>
            I parametri diretti vengono ricalcolati istantaneamente combinando l'età e i biomarcatori dello stile di vita con le sollecitazioni indotte dallo Sforzo Fisico Attivo.
        </p>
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
    _, _, auto_curve, _ = simula_flux = simula_flusso_hr(K_val, basale, reat_dinamica, soglia_dinamica, latenza_dinamica, tossicita_dinamica)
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

# --- NUOVA SEZIONE: NEUROBIOLOGIA E STATO DI FLOW ---
st.markdown("--- RGB")
st.header("🧠 Neurobiologia dello Stato di Flow e Impatto sui Parametri Cellulari")
st.markdown("""
Lo **Stato di Flow** (o *esperienza ottimale*) non rappresenta un'iperattivazione cerebrale indifferenziata, ma una straordinaria ed efficiente **riorganizzazione coordinata dell'attività neurale**. 
La risonanza magnetica funzionale (fMRI) e gli elettroencefalogrammi (EEG) svelano una firma biochimica ed elettrica precisa, che possiamo mappare direttamente sulle equazioni del nostro bio-simulatore cellulare:
""")

col_flow1, col_flow2 = st.columns(2)

with col_flow1:
    st.markdown("""
    ### 🔍 Meccanismi di Riorganizzazione Neurale
    
    *   **Ipofrontalità Transitoria:** 
        Si registra una temporanea e selettiva disattivazione della **corteccia prefrontale (PFC)**. Questo spegne l'autocritica conscia, l'iper-analisi e la percezione del tempo. L'esecuzione diventa fulminea, istintiva ed esente da esitazioni bloccanti.
    *   **Sincronia Inter-Rete (DMN, CEN, SN):** 
        Nel flow si assiste alla soppressione del *Default Mode Network* (DMN, responsabile della distrazione e del pensiero autoreferenziale o ansioso) in favore di un'interfazione fluida tra il *Salience Network* (SN, che filtra e isola gli stimoli utili) e il *Central Executive Network* (CEN, deputato all'attenzione esecutiva concentrata).
    *   **Transizione Spettrale delle Onde Cerebrali:** 
        Le oscillazioni elettriche neuronali abbandonano il ritmo *Beta* (veglia analitica attiva/stress, 12-30 Hz) per sintonizzarsi sulle frequenze **Alfa** (8-12 Hz) e **Theta** (4-8 Hz), che riflettono un profondo stato di rilassamento vigile, elaborazione integrata delle informazioni e intuito creativo.
    *   **La Cascata Neurochimica del Flow:**
        Si assiste a un rilascio sinergico di:
        1.  **Dopamina e Noradrenalina:** Amplificano la concentrazione e restringono l'attenzione (focus visivo e cognitivo).
        2.  **Serotonina ed Endorfine:** Mitigano la percezione della fatica e dello sforzo muscolare, infondendo profonda gratificazione biologica e benessere.
    """)

with col_flow2:
    st.markdown("""
    ### 🔗 Nessi Logici e Variazioni Parametriche nel Simulatore
    
    All'interno del nostro modello cellulare, lo stabilizzarsi del **Flow** si traduce in variazioni dei parametri diretti:
    
    *   **Abbattimento drastico della Latenza Biologica ($\tau \to 0.5$ s):**
        L'ipofrontalità transitoria e la transizione ad onde Alfa/Theta reducono i tempi morti di elaborazione cognitiva della cellula. La risposta neurotrasmettitrice non è ostacolata dall'autoconsapevolezza frenante, azzerando quasi la latenza simpatica cellulare di reazione.
    
    *   **Innalzamento Ormetico della Soglia Critica (+$1.5$ punti):**
        Il rilascio massiccio di endorfine (analgesici endogeni) ed endocannabinoidi aumenta la tolleranza sistemica al carico di lavoro. La soglia oltre la quale i lisosomi e i meccanismi di reazione cellulare entrano in esaurimento viene spinta molto più in alto.
    
    *   **Stabilizzazione dell'Autofagia Basale ($A_{\text{basale}}$):**
        La serotonina riduce lo stato infiammatorio sistemico di sottofondo indotto dallo stress preesistente, assicurando che la clearance cellulare basale continui a operare a livelli ottimali senza crollare precocemente.
    
    *   **Attenuazione del Tasso di Tossicità ($\alpha$):**
        L'azione antiossidante della dopamina e la soppressione del DMN minimizzano l'inutile 'rumore termico' (scorie metaboliche originate dal rimuginio e dal sovraccarico attentivo disordinato), riducendo la generazione di detriti biochimici per unità di tempo.
    """)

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
st.markdown("Inserisci le metriche biologiche e comportamentali del collaboratore per calcolare l'intensità di stimolazione ottimale $K$ ed evitare il rischio burnout.")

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

# --- MOTORE DI CALCOLO FISIOLOGICO ---
t_hr = np.linspace(0, 100, 500)
dt_hr = t_hr[1] - t_hr[0]
stress_base_hr = 1.0 / (1 + np.exp(-0.15 * (t_hr - 30)))

# Calcolo parametri biochimici indiretti
basale = max(0.1, (sonno - 4) * 0.3) if sonno >= 4 else 0.1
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

# Classificazione HR basata sui parametri finali
if K_ottimo >= 1.2 and final_scorie < 1.0:
    classe = "Fuoriclasse Altamente Sostenibile (High Performer)"
    colore = "#2ecc71"
    desc = "L'individuo mostra una tolleranza allo stress eccellente con recupero ottimale."
elif K_ottimo >= 0.8 and final_scorie < 2.0:
    classe = "Professionista Solido (Balanced Performer)"
    colore = "#3498db"
    desc = "Ottimo bilanciamento tra produttività e recupero biologico."
elif final_scorie >= 4.0:
    classe = "Profilo a Rischio Esaurimento (High Burnout Risk)"
    colore = "#e74c3c"
    desc = "Soglia biologica compromessa o insufficiente riposo. Ridurre il carico di lavoro."
else:
    classe = "Profilo Conservativo (Low Activation)"
    colore = "#f39c12"
    desc = "Lavoro stabile all'interno della propria zona di comfort."

# Visualizzazione metriche di sintesi
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("K Ottimale", f"{K_ottimo:.2f}")
with col2:
    st.metric("Performance Cognitiva", f"{max_perf:.1f}")
with col3:
    st.metric("Sostenibilità Biologica", f"{sostenibilita:.1f}%")
with col4:
    st.metric("Scorie Finali", f"{final_scorie:.2f}")

# Tabella stile Dark ad alto contrasto
st.markdown(f"""
<div style='background-color:#000000; padding:20px; border-radius:10px; border: 2px solid #333333; margin-top: 20px;'>
    <h3 style='color:#ffffff; margin-top:0;'>Report Clinico-Attitudinale: {nome}</h3>
    <p style='font-size:1.15em;'>Stato: <span style='color:{colore}; font-weight:bold;'>{classe}</span></p>
    <p style='color:#bbbbbb;'>{desc}</p>
</div>
""", unsafe_allow_html=True)

# Rappresentazioni grafiche della simulazione
col_g1, col_g2, col_g3 = st.columns(3)
with col_g1:
    fig1, ax1 = plt.subplots(figsize=(5, 4))
    fig1.patch.set_facecolor('#000000')
    ax1.set_facecolor('#111111')
    ax1.plot(K_values, performance_results, color='#9b59b6', linewidth=2.5)
    ax1.axvline(x=K_ottimo, color='gold', linestyle='--')
    ax1.scatter(K_ottimo, max_perf, color='red', s=80, zorder=5)
    ax1.tick_params(colors='white')
    ax1.set_title("Ottimizzazione Produttività", color='white')
    ax1.set_xlabel("Moltiplicatore di Carico (K)", color='white')
    ax1.set_ylabel("Performance", color='white')
    ax1.grid(True, color='#222222')
    st.pyplot(fig1)

with col_g2:
    fig2, ax2 = plt.subplots(figsize=(5, 4))
    fig2.patch.set_facecolor('#000000')
    ax2.set_facecolor('#111111')
    ax2.plot(t_hr, stress_opt, 'r-', label='Stress Ottimo')
    ax2.plot(t_hr, autofagia_opt, 'g-', label='Autofagia (A)')
    ax2.plot(t_hr, scorie_opt, color='brown', linestyle='--', label='Scorie')
    ax2.tick_params(colors='white')
    ax2.set_title("Dinamica Fisiologica nel Tempo", color='white')
    ax2.legend(facecolor='#111111', edgecolor='none', labelcolor='white')
    ax2.grid(True, color='#222222')
    st.pyplot(fig2)

with col_g3:
    fig3, ax3 = plt.subplots(figsize=(5, 4))
    fig3.patch.set_facecolor('#000000')
    ax3.set_facecolor('#111111')
    avg_autophagy_per_K = []
    for K in K_values:
        _, _, auto_curve, _ = simula_performance_hr(K)
        avg_autophagy_per_K.append(np.mean(auto_curve))

    ax3.plot(K_values * 8, avg_autophagy_per_K, color='#1abc9c', linewidth=2.5, label='Flusso Medio')
    opt_stress_level = K_ottimo * 8
    opt_autophagy_level = np.mean(autofagia_opt)
    ax3.scatter(opt_stress_level, opt_autophagy_level, color='gold', s=100, zorder=5, label='Punto di K Ottimo')
    ax3.tick_params(colors='white')
    ax3.set_title("Intensità Lavoro vs Autofagia", color='white')
    ax3.set_xlabel("Intensità del Lavoro (Stress N)", color='white')
    ax3.set_ylabel("Livello di Autofagia (A)", color='white')
    ax3.legend(facecolor='#111111', edgecolor='none', labelcolor='white')
    ax3.grid(True, color='#222222')
    st.pyplot(fig3)

# --- GUIDA AI GRAFICI E PARAMETRI UTENTE ---
st.markdown("--- ")
st.header("📖 Guida all'interpretazione dei Grafici e dei Parametri")

col_desc1, col_desc2 = st.columns(2)

with col_desc1:
    st.subheader("📉 Come Funzionano i Grafici")
    st.markdown("""
    1. **Ottimizzazione Produttività (Grafico 1):** Mostra la curva di efficienza cognitiva globale del dipendente. Rappresenta la performance integrata in relazione al carico di lavoro applicato ($K$). La linea verticale gialla indica il **punto ottimale di massima produttività sostenibile** prima che l'individuo collassi nel burnout.
    2. **Dinamica Fisiologica nel Tempo (Grafico 2):** Rappresenta i flussi dinamici simulati per il $K$ ottimale. Mostra come cresce lo stress (curva rossa), come risponde l'autofagia biologica (curva verde) e l'andamento dell'accumulo di detriti/tossine cellulari (linea marrone tratteggiata).
    3. **Intensità Lavoro vs Autofagia (Grafico 3):** Evidenzia l'andamento del flusso autofagico medio in funzione del carico di lavoro applicato. Dimostra graficamente la transizione tra l'attivazione utile dell'autofagia e la sua successiva saturazione e crollo.
    """)

with col_desc2:
    st.subheader("🏃‍♂️ Impatto dei Parametri Umani")
    st.markdown("""
    * **Età Anagrafica ed Infiammazione:** Incrementano la vulnerabilità cellulare e il tasso di tossicità delle scorie, oltre ad aumentare il tempo di reazione della cellula (latenza). Nei grafici, un'alta infiammazione sposta la curva dell'autofagia (verde) verso destra, causando un precoce accumulo di scorie nel secondo grafico.
    * **Ore di Sonno:** Regolano direttamente l'**Autofagia Basale**. Un sonno ridotto abbassa il punto di partenza della curva verde (Grafico 2), rendendo la rimozione delle tossine molto meno efficiente e accelerando il burnout.
    * **Sport ed Attività Fisica:** Incrementano la reattività cellulare e innalzano la **Soglia Critica** di tolleranza. Sul primo grafico, lo sport sposta il punto di ottimo ($K$ ottimale) verso destra, indicando una maggiore resilienza biologica a carichi di lavoro importanti.
    * **Qualità della Dieta:** Riduce la produzione basale di radicali liberi e tossine. Una dieta povera aumenta la pendenza della linea marrone (scorie) nel secondo grafico, portando a un rapido danno tissutale anche per bassi livelli di stress.
    """)

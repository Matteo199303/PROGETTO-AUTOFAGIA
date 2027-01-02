import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.lines as mlines

st.set_page_config(page_title="Autofagia & Onde Cerebrali Dashboard", layout="wide")

st.title("🧬 Simulatore Interattivo: Autofagia, Prestazione e Onde Cerebrali")

# Descrizione iniziale dell'autofagia e del fattore K in risalto
st.info("""
**Che cos'è l'Autofagia?**
L'autofagia (dal greco *"mangiare se stessi"*) è il meccanismo biologico fondamentale con cui le cellule degradano, riciclano e rinnovano i propri componenti danneggiati o obsoleti (come organelli e proteine accumulate). Questo processo di "pulizia cellulare" è cruciale per la sopravvivenza, la produzione di energia e il mantenimento della salute dei tessuti, in particolare nel cervello.
""")

st.success("""
**Che cos'è il Fattore K?**
Il **Fattore K** è definito come il **parametro di Flow dell'autofagia**, il quale determina il massimo potenziale prestazionale e cognitivo di un individuo. Rappresenta l'efficienza della clearance cellulare in rapporto allo stress subito: quando l'autofagia è ottimale (intorno al 70%), il Fattore K massimizza la salute e la prestazione cellulare, agendo come un vero e proprio indicatore dello stato di flusso biologico.
""")

st.markdown("""
Questa applicazione web interattiva unisce i modelli di simulazione biologica e neurologica sviluppati nel notebook.
Usa il menu a sinistra per navigare tra le simulazioni e modificare i parametri in tempo reale.
""")

# Sidebar di navigazione
page = st.sidebar.radio("Seleziona Simulazione", ["1. Autofagia & Fattore K di Flow", "2. Onde Cerebrali & Flusso Autofagico"])

if page == "1. Autofagia & Fattore K di Flow":
    st.header("🔬 Modello di Simulazione dell'Autofagia e del Fattore K")
    st.markdown("""
    Esplora come l'attività autofagica e il fattore di flow cellulare ($K$) variano in funzione dello Stress Cellulare e della Disponibilità di Nutrienti.

    ### 📌 Parametri che determinano l'Autofagia:

    1. **Disponibilità di Nutrienti (Stato Energetico):**
       * **Carenza di nutrienti:** La scarsità di aminoacidi o glucosio disattiva il complesso **mTORC1** (un inibitore dell'autofagia) e attiva la chinasi **AMPK** (un promotore), avviando il processo di riciclo cellulare.

    2. **Stress Cellulare:**
       * **Stress Ossidativo (ROS) e del Reticolo Endoplasmatico (ER):** L'accumulo di radicali liberi o proteine mal ripiegate stimola l'autofagia per eliminare i componenti danneggiati.
       * **Ipossia:** La mancanza di ossigeno promuove l'autofagia come via di sopravvivenza energetica.

    3. **Fattori di Crescita e Segnali Ormonali:**
       * Ormoni come l'**insulina** (associati allo stato sazio) bloccano l'autofagia, mentre ormoni come il **glucagone** (associati al digiuno) la stimolano.

    4. **Infezioni e Patogeni (Xenofagia):**
       * La rilevazione di virus o batteri intracellulari attiva l'autofagia selettiva per catturare e distruggere gli agenti infettivi.
    """)

    # Slider per personalizzare la vista o i parametri in tempo reale
    st.sidebar.subheader("Parametri del Grafico")
    elev_val = st.sidebar.slider("Elevazione (Vista 3D)", 0, 90, 25)
    azim_val = st.sidebar.slider("Azimut (Vista 3D)", -180, 180, -125)

    # Generazione dei dati
    stress_range = np.linspace(0, 100, 50)
    nutrienti_range = np.linspace(0, 100, 50)
    Stress, Nutrienti = np.meshgrid(stress_range, nutrienti_range)

    # Formule del modello
    attivazione = Stress * 1.2 + (100 - Nutrienti) * 0.8
    Autofagia = 100 / (1 + np.exp(-(attivazione - 60) / 15))

    base_performance = 100 - 0.5 * Stress
    ottimo_autofagia = np.exp(-((Autofagia - 70) ** 2) / (2 * (25 ** 2)))
    Fattore_K = np.clip(base_performance * (0.3 + 0.7 * ottimo_autofagia), 0, 100)

    # Plotting
    fig = plt.figure(figsize=(15, 6.5))

    # Pannello 1: Autofagia
    ax1 = fig.add_subplot(1, 2, 1, projection='3d')
    surf1 = ax1.plot_surface(Stress, Nutrienti, Autofagia, cmap='viridis', edgecolor='none', alpha=0.9)
    ax1.set_title('Superficie dell\'Autofagia (%)', fontsize=12, fontweight='bold', pad=10)
    ax1.set_xlabel('Stress (%)')
    ax1.set_ylabel('Nutrienti (%)')
    ax1.set_zlabel('Autofagia (%)')
    fig.colorbar(surf1, ax=ax1, shrink=0.5, aspect=10, label='Livello Autofagia')
    ax1.view_init(elev=elev_val, azim=azim_val)

    # Pannello 2: Fattore K
    ax2 = fig.add_subplot(1, 2, 2, projection='3d')
    surf2 = ax2.plot_surface(Stress, Nutrienti, Fattore_K, cmap='plasma', edgecolor='none', alpha=0.9)
    ax2.set_title('Superficie del Fattore K (%)', fontsize=12, fontweight='bold', pad=10)
    ax2.set_xlabel('Stress (%)')
    ax2.set_ylabel('Nutrienti (%)')
    ax2.set_zlabel('Fattore K (%)')
    fig.colorbar(surf2, ax=ax2, shrink=0.5, aspect=10, label='Fattore K')
    ax2.view_init(elev=elev_val, azim=azim_val)

    plt.tight_layout()
    st.pyplot(fig)

    # Calcolo interattivo puntuale
    st.subheader("🔍 Calcolatore Puntuale")
    col1, col2 = st.columns(2)
    with col1:
        s_input = st.slider("Seleziona Stress Cellulare (%)", 0.0, 100.0, 50.0)
    with col2:
        n_input = st.slider("Seleziona Disponibilità Nutrienti (%)", 0.0, 100.0, 50.0)

    att_pt = s_input * 1.2 + (100 - n_input) * 0.8
    auto_pt = 100 / (1 + np.exp(-(att_pt - 60) / 15))
    base_perf_pt = 100 - 0.5 * s_input
    ottimo_pt = np.exp(-((auto_pt - 70) ** 2) / (2 * (25 ** 2)))
    k_pt = np.clip(base_perf_pt * (0.3 + 0.7 * ottimo_pt), 0, 100)

    res1, res2 = st.columns(2)
    res1.metric("Livello di Autofagia Stimato", f"{auto_pt:.2f} %")
    res2.metric("Fattore K di Prestazione", f"{k_pt:.2f} %")

elif page == "2. Onde Cerebrali & Flusso Autofagico":
    st.header("🧠 Onde Cerebrali (Alfa, Beta, Theta) e Flusso Autofagico")
    st.markdown("""
    Analizza l'equilibrio elettroencefalografico (EEG) indotto dalla clearance sinaptica (Flusso Autofagico) e dal sovraccarico cognitivo (Affaticamento).
    """)

    st.sidebar.subheader("Parametri della Mappa 3D")
    elev_val_2 = st.sidebar.slider("Elevazione", 0, 90, 20)
    azim_val_2 = st.sidebar.slider("Azimut", -180, 180, -120)
    alpha_val = st.sidebar.slider("Opacità Superfici (Alpha)", 0.1, 1.0, 0.6)

    flusso_range = np.linspace(0, 100, 50)
    affaticamento_range = np.linspace(0, 100, 50)
    Flusso, Affaticamento = np.meshgrid(flusso_range, affaticamento_range)

    # Calcolo Onde
    Alfa = np.clip(70 * np.exp(- (Affaticamento ** 2) / (2 * (40 ** 2))) * (0.3 + 0.7 * (Flusso / 100.0)), 0, 100)
    Beta = np.clip((40 + 0.4 * Affaticamento) * (1.2 - 0.4 * (Flusso / 100.0)), 0, 100)
    Theta = np.clip(60 * (Flusso / 100.0) * (Affaticamento / 100.0) + 10, 0, 100)

    # Plotting
    fig2 = plt.figure(figsize=(12, 8))
    ax = fig2.add_subplot(1, 1, 1, projection='3d')

    surf_alfa = ax.plot_surface(Flusso, Affaticamento, Alfa, cmap='Blues', edgecolor='none', alpha=alpha_val)
    surf_beta = ax.plot_surface(Flusso, Affaticamento, Beta, cmap='Reds', edgecolor='none', alpha=alpha_val)
    surf_theta = ax.plot_surface(Flusso, Affaticamento, Theta, cmap='Greens', edgecolor='none', alpha=alpha_val)

    ax.set_title('Mappa 3D delle Onde Cerebrali', fontsize=14, fontweight='bold', pad=20)
    ax.set_xlabel('Flusso Autofagico (%)')
    ax.set_ylabel('Affaticamento Mentale (%)')
    ax.set_zlabel('Intensità Onde (%)')

    blue_patch = mlines.Line2D([], [], color='blue', label='Onde Alfa (Focus/Relax)')
    red_patch = mlines.Line2D([], [], color='red', label='Onde Beta (Stress/Attività)')
    green_patch = mlines.Line2D([], [], color='green', label='Onde Theta (Rigenerazione)')
    ax.legend(handles=[blue_patch, red_patch, green_patch], loc='upper left', fontsize=10)

    ax.view_init(elev=elev_val_2, azim=azim_val_2)
    plt.tight_layout()
    st.pyplot(fig2)

    # Calcolo interattivo puntuale per Onde
    st.subheader("📊 Analisi dello Spettro Personalizzato")
    col1_2, col2_2 = st.columns(2)
    with col1_2:
        f_input = st.slider("Seleziona Flusso Autofagico (%)", 0.0, 100.0, 50.0)
    with col2_2:
        aff_input = st.slider("Seleziona Affaticamento Mentale (%)", 0.0, 100.0, 50.0)

    alfa_pt = np.clip(70 * np.exp(- (aff_input ** 2) / (2 * (40 ** 2))) * (0.3 + 0.7 * (f_input / 100.0)), 0, 100)
    beta_pt = np.clip((40 + 0.4 * aff_input) * (1.2 - 0.4 * (f_input / 100.0)), 0, 100)
    theta_pt = np.clip(60 * (f_input / 100.0) * (aff_input / 100.0) + 10, 0, 100)

    r1, r2, r3 = st.columns(3)
    r1.metric("Onde Alfa (Focus/Relax)", f"{alfa_pt:.2f} %", delta="Ottimale" if alfa_pt > 45 else "Basso")
    r2.metric("Onde Beta (Stress/Attività)", f"{beta_pt:.2f} %", delta="Elevato" if beta_pt > 55 else "Gestibile", delta_color="inverse")
    r3.metric("Onde Theta (Riparazione/Sonno)", f"{theta_pt:.2f} %", delta="Attivo" if theta_pt > 30 else "Inattivo")

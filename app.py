import streamlit as st
import pandas as pd
import joblib
import plotly.express as px

st.set_page_config(page_title="Dashboard Trafic RATP", layout="wide")

st.title("🚇 Dashboard d'Analyse du Trafic RATP (2021)")
st.write("Bienvenue sur l'interface d'analyse prédictive du trafic générée en mode commando.")

# 1. Charger les données et le modèle
@st.cache_data
def load_data():
    df = pd.read_csv('trafic_nettoye.csv')
    modele = joblib.load('modele_ratp_reel.pkl')
    dict_reseau = joblib.load('dict_reseau.pkl')
    dict_ville = joblib.load('dict_ville.pkl')
    return df, modele, dict_reseau, dict_ville

df, modele, dict_reseau, dict_ville = load_data()

# --- PARTIE 1 : VISUALISATION (Demandé dans le sujet) ---
st.header("📊 Analyse Exploratoire des Données")

col1, col2 = st.columns(2)

with col1:
    st.subheader("🏆 Top 10 des stations les plus fréquentées")
    top_10 = df.nlargest(10, 'Trafic')
    fig1 = px.bar(top_10, x='Station', y='Trafic', color='Réseau', 
                  labels={'Trafic': 'Nombre de voyageurs', 'Station': 'Stations'},
                  template="plotly_dark")
    st.plotly_chart(fig1, use_container_width=True)

with col2:
    st.subheader("📊 Répartition du trafic global (Métro vs RER)")
    fig2 = px.pie(df, values='Trafic', names='Réseau', hole=0.4, template="plotly_dark")
    st.plotly_chart(fig2, use_container_width=True)

st.markdown("---")

# --- PARTIE 2 : PRÉDICTION / SIMULATION (Demandé dans le sujet) ---
st.header("🔮 Simulateur de Trafic (Machine Learning)")
st.write("Configurez une station théorique pour que l'IA estime son trafic annuel :")

col3, col4 = st.columns(2)

with col3:
    # 1. Choix du réseau
    choix_reseau = st.selectbox("Choisir le Réseau :", list(dict_reseau.values()))
    reseau_num = [k for k, v in dict_reseau.items() if v == choix_reseau][0]

    # 2. FILTRE DYNAMIQUE : On ne garde que les villes associées au réseau choisi
    villes_possibles = df[df['Réseau'] == choix_reseau]['Ville'].unique()
    
    # 3. Choix de la ville (filtrée et triée par ordre alphabétique)
    choix_ville = st.selectbox("Choisir la Ville :", sorted(villes_possibles))
    ville_num = [k for k, v in dict_ville.items() if v == choix_ville][0]

with col4:
    # Arrondissement
    arrondissement = st.number_input("Arrondissement (Mettre 0 si hors de Paris) :", min_value=0, max_value=20, value=0)
    # Nombre de correspondances
    nb_corresp = st.slider("Nombre de lignes en correspondance dans cette station :", min_value=0, max_value=5, value=1)

# Bouton magique pour lancer l'IA
if st.button("🚀 Prédire le trafic annuel"):
    # Organiser les entrées exactement comme pour l'entraînement
    features = pd.DataFrame([[reseau_num, ville_num, arrondissement, nb_corresp]], 
                            columns=['Réseau_Num', 'Ville_Num', 'Arrondissement pour Paris', 'Nb_Correspondances'])
    
    # Faire la prédiction
    prediction = modele.predict(features)[0]
    
    st.success(f"📈 Le trafic annuel estimé par notre IA pour ce type de station est de : **{int(prediction):,} voyageurs / an**")
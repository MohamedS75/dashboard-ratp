import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
import joblib

print("⏳ Lecture de ton fichier trafic2021.csv...")

# 1. On charge ton fichier (on gère le fait qu'il y ait des ; ou des virgules)
try:
    df = pd.read_csv('trafic2021.csv', sep=';')
except:
    df = pd.read_csv('trafic2021.csv', sep=',')

# 2. Nettoyage rapide automatique pour l'IA
# On remplace les cases vides des correspondances par des 0
colonnes_corresp = [c for c in df.columns if 'Correspondar' in c]
for col in colonnes_corresp:
    df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)

# On compte le nombre total de correspondances par station
df['Nb_Correspondances'] = (df[colonnes_corresp] > 0).sum(axis=1)

# On remplace les arrondissements vides (hors Paris) par 0
if 'Arrondissement pour Paris' in df.columns:
    df['Arrondissement pour Paris'] = df['Arrondissement pour Paris'].fillna(0)
else:
    df['Arrondissement pour Paris'] = 0

# 3. On transforme le texte (Métro/RER, Ville) en nombres pour l'IA
df['Réseau_Num'] = df['Réseau'].astype('category').cat.codes
df['Ville_Num'] = df['Ville'].astype('category').cat.codes

# On sauvegarde les dictionnaires pour le Dashboard plus tard
joblib.dump(dict(enumerate(df['Réseau'].astype('category').cat.categories)), 'dict_reseau.pkl')
joblib.dump(dict(enumerate(df['Ville'].astype('category').cat.categories)), 'dict_ville.pkl')
joblib.dump(df['Station'].tolist(), 'liste_stations.pkl')

# 4. On choisit les fonctionnalités d'entrée (X) et ce qu'on veut prédire (y : le Trafic)
X = df[['Réseau_Num', 'Ville_Num', 'Arrondissement pour Paris', 'Nb_Correspondances']]
y = df['Trafic']

# 5. Entraînement de l'IA (Random Forest)
print("🧠 Entraînement de l'IA sur tes données...")
modele = RandomForestRegressor(n_estimators=100, random_state=42)
modele.fit(X, y)

# 6. Sauvegarde du modèle et du dataset nettoyé
joblib.dump(modele, 'modele_ratp_reel.pkl')
df.to_csv('trafic_nettoye.csv', index=False)

print("✅ Terminé ! Modèle 'modele_ratp_reel.pkl' et données sauvegardés.")
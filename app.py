import streamlit as st
import numpy as np
from matplotlib import pyplot as plt
from pandas import read_csv
import pandas as pd
import seaborn as sns
from pandas.plotting import scatter_matrix

st.sidebar.title("Beans & Pods ☕")
menu = st.sidebar.selectbox("Navigation", [
    'Les données',
    'Peek at the data',
    'Statistiques',
    'Corrélation',
    'Visualisation',
    'Rapport'
])

st.markdown(
    """
    <div style='text-align:center'>
    <h1> Analyse des Ventes - Beans & Pods ☕ </h1>
    <p style='color:blue'> Statistiques descriptives : Cas des ventes de café </p>
    </div>
    """, unsafe_allow_html=True
)

# ── Chargement des données ──
chemin = 'BeansDataSet.csv'
data = read_csv(chemin)
data = data.dropna(how='all')
data = data.reset_index(drop=True)

cols_produits = ['Robusta', 'Arabica', 'Espresso', 'Lungo', 'Latte', 'Cappuccino']

# ══════════════════════════════════════════════
# Les données
# ══════════════════════════════════════════════
if menu == 'Les données':
    st.header('Affichage des données')
    st.dataframe(data)

# ══════════════════════════════════════════════
# Peek at the data
# ══════════════════════════════════════════════
elif menu == 'Peek at the data':
    st.header('Peek at the data :')

    st.subheader('Les dimensions :')
    st.write('Le nombre d\'enregistrements :', data.shape[0])
    st.write('Le nombre de descripteurs :', data.shape[1])

    st.subheader('Les 5 premières lignes :')
    st.dataframe(data.head())

    st.subheader('Les 5 dernières lignes :')
    st.dataframe(data.tail())

    st.header('Les types des données :')
    st.write(data.dtypes)

    st.header('Distribution par Canal de Vente')
    count_channel = data.groupby('Channel').size()
    st.write(count_channel)

    figure, ax = plt.subplots()
    data['Channel'].value_counts().plot(kind='bar', color=['#8B4513', '#D4A96A'], ax=ax)
    ax.set_xlabel('Canal : Online ou Store')
    ax.set_ylabel('Nombre de transactions')
    ax.set_title('Transactions par Canal')
    st.pyplot(figure)

    figure, ax = plt.subplots()
    data['Channel'].value_counts().plot(kind='pie', colors=['#8B4513', '#D4A96A'], ax=ax, autopct='%1.1f%%')
    ax.set_ylabel('')
    ax.set_title('Répartition par Canal')
    st.pyplot(figure)

    st.header('Distribution par Région')
    count_region = data.groupby('Region').size()
    st.write(count_region)

    figure, ax = plt.subplots()
    data['Region'].value_counts().plot(kind='bar', color=['#5C3317', '#8B4513', '#D4A96A'], ax=ax)
    ax.set_xlabel('Région')
    ax.set_ylabel('Nombre de transactions')
    ax.set_title('Transactions par Région')
    st.pyplot(figure)

    figure, ax = plt.subplots()
    data['Region'].value_counts().plot(kind='pie', colors=['#5C3317', '#8B4513', '#D4A96A'], ax=ax, autopct='%1.1f%%')
    ax.set_ylabel('')
    ax.set_title('Répartition par Région')
    st.pyplot(figure)

# ══════════════════════════════════════════════
# Statistiques
# ══════════════════════════════════════════════
elif menu == 'Statistiques':
    st.header('Statistiques descriptives')
    st.write(data[cols_produits].describe())

    st.header('La Moyenne :')
    st.write(data[cols_produits].mean())

    st.header('La Médiane :')
    st.write(data[cols_produits].median())

    st.header('L\'Écart-type :')
    st.write(data[cols_produits].std())

    st.header('La Variance :')
    st.write(data[cols_produits].var())

    st.header('L\'Étendue :')
    etendu = data[cols_produits].max() - data[cols_produits].min()
    st.write(etendu)

    st.header('Les valeurs manquantes :')
    st.write(data.isnull().sum())
    st.write('Total :', data.isnull().sum().sum())

# ══════════════════════════════════════════════
# Corrélation
# ══════════════════════════════════════════════
elif menu == 'Corrélation':
    st.header('La corrélation de Pearson')
    figure, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        data[cols_produits].corr(method='pearson'),
        annot=True, fmt='.2f', cmap='coolwarm', ax=ax
    )
    ax.set_title('Matrice de Corrélation (Pearson)')
    st.pyplot(figure)

    st.header('La corrélation de Spearman')
    figure, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        data[cols_produits].corr(method='spearman'),
        annot=True, fmt='.2f', cmap='coolwarm', ax=ax
    )
    ax.set_title('Matrice de Corrélation (Spearman)')
    st.pyplot(figure)

# ══════════════════════════════════════════════
# Visualisation
# ══════════════════════════════════════════════
elif menu == 'Visualisation':
    st.header('Techniques de visualisations :')

    st.subheader('Histogramme des variables :')
    data[cols_produits].hist(bins=20, figsize=(15, 10), grid=True, layout=(2, 3))
    st.pyplot(plt.gcf())

    st.subheader('Graphes de densités :')
    data[cols_produits].plot(
        kind='density', layout=(2, 3), figsize=(15, 10),
        subplots=True, sharex=False, sharey=False
    )
    st.pyplot(plt.gcf())

    st.subheader('Scatter Matrices :')
    scatter_matrix(data[cols_produits], figsize=(15, 15), c='green')
    st.pyplot(plt.gcf())

    st.subheader('Les Boites à Moustaches :')
    data[cols_produits].plot(
        kind='box', layout=(2, 3), figsize=(15, 10),
        subplots=True, sharex=False, sharey=False
    )
    st.pyplot(plt.gcf())

    # ── Tableau des outliers (même logique que Cours 6) ──
    st.subheader('Les Valeurs Aberrantes (Outliers) :')
    df = data[cols_produits]
    resultat = []

    for col in df.columns:
        Q1 = np.percentile(df[col], 25)
        Q2 = np.percentile(df[col], 50)   # La médiane
        Q3 = np.percentile(df[col], 75)

        IQR = Q3 - Q1
        born_inf = Q1 - 1.5 * IQR
        born_sup = Q3 + 1.5 * IQR
        nb_out_inf = np.sum(df[col] < born_inf)
        nb_out_sup = np.sum(df[col] > born_sup)
        nb_total = nb_out_inf + nb_out_sup

        resultat.append({
            "Produit":    col,
            "Q1":         round(Q1, 2),
            "Q2":         round(Q2, 2),
            "Q3":         round(Q3, 2),
            "Born_inf":   round(born_inf, 2),
            "Born_sup":   round(born_sup, 2),
            "nb_out_inf": nb_out_inf,
            "nb_out_sup": nb_out_sup,
            "Total":      nb_total
        })

    resultat_df = pd.DataFrame(resultat).sort_values("Total", ascending=False)
    st.dataframe(resultat_df)

# ══════════════════════════════════════════════
# Rapport
# ══════════════════════════════════════════════
else:
    st.header('Rapport d\'analyse :')

    meilleur_produit   = data[cols_produits].sum().idxmax()
    pire_produit       = data[cols_produits].sum().idxmin()
    meilleure_region   = data.groupby('Region')[cols_produits].sum().sum(axis=1).idxmax()
    meilleur_canal     = data.groupby('Channel')[cols_produits].sum().sum(axis=1).idxmax()
    ventes_par_produit = data[cols_produits].sum().sort_values(ascending=False)

    st.subheader('1. Résumé Général')
    col1, col2 = st.columns(2)
    col1.metric('⭐ Meilleur Produit',       meilleur_produit)
    col1.metric('📉 Produit le Moins Vendu', pire_produit)
    col2.metric('🗺️ Région la Plus Forte',  meilleure_region)
    col2.metric('🛒 Canal le Plus Fort',     meilleur_canal)

    st.markdown('---')
    st.subheader('2. Ventes Totales par Produit')
    figure, ax = plt.subplots(figsize=(10, 5))
    ventes_par_produit.plot(kind='bar', color='#8B4513', ax=ax)
    ax.set_title('Ventes Totales par Produit')
    ax.set_xlabel('Produit')
    ax.set_ylabel('Ventes ($)')
    ax.grid(True, alpha=0.3)
    st.pyplot(figure)

    st.markdown('---')
    st.subheader('3. Ventes Moyennes par Région')
    region_moy = data.groupby('Region')[cols_produits].mean().round(2)
    st.dataframe(region_moy)

    figure, ax = plt.subplots(figsize=(10, 5))
    region_moy.T.plot(kind='bar', ax=ax, color=['#5C3317', '#8B4513', '#D4A96A'])
    ax.set_title('Ventes Moyennes par Région et Produit')
    ax.set_xlabel('Produit')
    ax.set_ylabel('Ventes Moyennes ($)')
    ax.legend(title='Région')
    ax.grid(True, alpha=0.3)
    plt.xticks(rotation=30)
    st.pyplot(figure)

    st.markdown('---')
    st.subheader('4. Ventes Moyennes par Canal')
    canal_moy = data.groupby('Channel')[cols_produits].mean().round(2)
    st.dataframe(canal_moy)

    figure, ax = plt.subplots(figsize=(10, 5))
    canal_moy.T.plot(kind='bar', ax=ax, color=['#8B4513', '#D4A96A'])
    ax.set_title('Ventes Moyennes par Canal et Produit')
    ax.set_xlabel('Produit')
    ax.set_ylabel('Ventes Moyennes ($)')
    ax.legend(title='Canal')
    ax.grid(True, alpha=0.3)
    plt.xticks(rotation=30)
    st.pyplot(figure)

    st.markdown('---')
    st.subheader('5. Recommandations Marketing')
    st.markdown(f"""
    **Sur la base de l'analyse des données :**

    - ☕ **Investir davantage sur le produit {meilleur_produit}** : c'est le produit qui génère le plus de revenus.
    - 🗺️ **Cibler la région {meilleure_region}** : elle représente le marché le plus important.
    - 🛒 **Renforcer le canal {meilleur_canal}** : il génère le plus de transactions.
    - 📣 **Promouvoir le produit {pire_produit}** : il est sous-performant et a du potentiel de croissance.
    - 📊 **Données supplémentaires à collecter** : dates des transactions, âge des clients, satisfaction client, coûts de revient par produit.
    """)

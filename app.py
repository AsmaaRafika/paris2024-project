import pandas as pd
import plotly.express as px
import gradio as gr
import pycountry_convert as pc
import html
import re
import json
import time
import joblib
import wandb

# ---------- Chargement ----------
ath = pd.read_csv("data/athletes_clean.csv")
medallists = pd.read_csv("data/medallists.csv")
medals_total = pd.read_csv("data/medals_total.csv")
events = pd.read_csv("data/events.csv")
venues = pd.read_csv("data/venues.csv")
schedules = pd.read_csv("data/schedules.csv")

# Médailles uniques (une médaille d'équipe = 1 seule médaille)
medals = (medallists
          .drop_duplicates(subset=["country_code", "discipline", "event", "medal_type"])
          .copy())
medals["medal_type"] = medals["medal_type"].str.replace(" Medal", "", regex=False)

PAYS = sorted(medals_total["country_code"].unique().tolist())
SPORTS = sorted(ath["discipline"].unique().tolist())
MEDAILLES = ["Gold", "Silver", "Bronze"]
COULEURS = {"Gold": "#D4AF37", "Silver": "#A8A9AD", "Bronze": "#CD7F32"}


# ---------- Pays : codes CIO -> ISO + continents ----------
IOC_TO_ISO = {
    "ALG":"DZA","ANG":"AGO","ANT":"ATG","ARU":"ABW","BAH":"BHS","BAN":"BGD","BAR":"BRB",
    "BER":"BMU","BHU":"BTN","BIZ":"BLZ","BOT":"BWA","BRN":"BHR","BRU":"BRN","BUL":"BGR",
    "BUR":"BFA","CAM":"KHM","CAY":"CYM","CGO":"COG","CHA":"TCD","CHI":"CHL","CRC":"CRI",
    "CRO":"HRV","DEN":"DNK","ESA":"SLV","FIJ":"FJI","GAM":"GMB","GBS":"GNB","GEQ":"GNQ",
    "GER":"DEU","GRE":"GRC","GRN":"GRD","GUA":"GTM","GUI":"GIN","HAI":"HTI","HON":"HND",
    "INA":"IDN","IRI":"IRN","ISV":"VIR","IVB":"VGB","KOS":"XKX","KSA":"SAU","KUW":"KWT",
    "LAT":"LVA","LBA":"LBY","LES":"LSO","LIB":"LBN","MAD":"MDG","MAS":"MYS","MAW":"MWI",
    "MGL":"MNG","MON":"MCO","MRI":"MUS","MTN":"MRT","MYA":"MMR","NCA":"NIC","NED":"NLD",
    "NEP":"NPL","NGR":"NGA","NIG":"NER","PAR":"PRY","PHI":"PHL","PLE":"PSE","POR":"PRT","PUR":"PRI",
    "RSA":"ZAF","SAM":"WSM","SEY":"SYC","SKN":"KNA","SLO":"SVN","SOL":"SLB","SRI":"LKA",
    "SUD":"SDN","SUI":"CHE","TAN":"TZA","TGA":"TON","TOG":"TGO","TPE":"TWN","UAE":"ARE",
    "URU":"URY","VAN":"VUT","VIE":"VNM","VIN":"VCT","ZAM":"ZMB","ZIM":"ZWE",
}
NOMS_CONT = {"AF":"Afrique","AS":"Asie","EU":"Europe",
             "NA":"Amérique du Nord","SA":"Amérique du Sud","OC":"Océanie"}

def continent_de(iso3):
    if iso3 == "XKX":
        return "Europe"
    if iso3 == "PRI":
        return "Amérique du Nord"
    try:
        a2 = pc.country_alpha3_to_country_alpha2(iso3)
        return NOMS_CONT[pc.country_alpha2_to_continent_code(a2)]
    except Exception:
        return "Autre"

medals["iso"] = medals["country_code"].map(lambda c: IOC_TO_ISO.get(c, c))
medals["continent"] = medals["iso"].map(continent_de)
print("Pays sans continent :", sorted(medals.loc[medals["continent"] == "Autre", "country_code"].unique()))

# ---------- Filtres globaux ----------
def filtrer(pays, sports, types):
    a, m = ath.copy(), medals.copy()
    if pays:
        a = a[a["country_code"].isin(pays)]
        m = m[m["country_code"].isin(pays)]
    if sports:
        a = a[a["discipline"].isin(sports)]
        m = m[m["discipline"].isin(sports)]
    if types:
        m = m[m["medal_type"].isin(types)]
    return a, m


# ---------- Onglet 1 ----------
def kpi_carte(titre, valeur, emoji):
    return f"""<div style="flex:1;min-width:140px;padding:16px;border-radius:12px;
    background:#f4f6fb;text-align:center;border:1px solid #dde3ef">
    <div style="font-size:28px">{emoji}</div>
    <div style="font-size:30px;font-weight:700;color:#1a1a1a">{valeur:,}</div>
    <div style="color:#555">{titre}</div></div>""".replace(",", " ")


def onglet1(pays, sports, types):
    a, m = filtrer(pays, sports, types)
    kpis = ('<div style="display:flex;gap:12px;flex-wrap:wrap">'
            + kpi_carte("Athlètes", a["code"].nunique(), "🏃")
            + kpi_carte("Pays", a["country_code"].nunique(), "🌍")
            + kpi_carte("Sports", a["discipline"].nunique(), "🏅")
            + kpi_carte("Médailles", len(m), "🥇")
            + kpi_carte("Épreuves", m["event"].nunique(), "📅")
            + "</div>")

    if m.empty:
        vide = px.scatter(title="Aucune donnée pour ces filtres")
        return kpis, vide, vide

    repart = m["medal_type"].value_counts().reset_index()
    repart.columns = ["Médaille", "Nombre"]
    donut = px.pie(repart, names="Médaille", values="Nombre", hole=0.5,
                   color="Médaille", color_discrete_map=COULEURS,
                   title="Répartition des médailles")

    top = (m.groupby("country_code").size().sort_values(ascending=False)
           .head(10).reset_index(name="Médailles"))
    top.columns = ["Pays", "Médailles"]
    barres = px.bar(top, x="Pays", y="Médailles", text="Médailles",
                    title="Top 10 des pays (médailles)")
    return kpis, donut, barres

 # ---------- Onglet 2 ----------
def onglet2(pays, sports, types):
    a, m = filtrer(pays, sports, types)
    if m.empty:
        vide = px.scatter(title="Aucune donnée pour ces filtres")
        return vide, vide, vide

    # 1) Carte du monde
    par_pays = (m.groupby(["iso", "country"]).size()
                .reset_index(name="Médailles"))
    carte = px.choropleth(par_pays, locations="iso", color="Médailles",
                          hover_name="country",
                          color_continuous_scale="YlOrRd",
                          title="Médailles par pays")
    carte.update_layout(margin=dict(l=0, r=0, t=40, b=0))

    # 2) Hiérarchie Continent -> Pays -> Sport -> Médaille
    hier = (m.groupby(["continent", "country", "discipline", "medal_type"])
            .size().reset_index(name="Médailles"))
    sun = px.sunburst(hier, path=["continent", "country", "discipline", "medal_type"],
                      values="Médailles", title="Continent → Pays → Sport → Médaille")

    # 3) Barres groupées : top 8 pays, par type de médaille
    top8 = m["country"].value_counts().head(8).index
    comp = (m[m["country"].isin(top8)]
            .groupby(["country", "medal_type"]).size()
            .reset_index(name="Médailles"))
    barres = px.bar(comp, x="country", y="Médailles", color="medal_type",
                    barmode="group", color_discrete_map=COULEURS,
                    category_orders={"medal_type": MEDAILLES},
                    labels={"country": "Pays", "medal_type": "Médaille"},
                    title="Comparaison des 8 premiers pays")
    return carte, sun, barres

# ---------- Onglet 3 ----------
def chercher(texte):
    """Recherche d'athlètes par nom (50 résultats max)."""
    if not texte or len(texte.strip()) < 2:
        return gr.update(choices=[], value=None)
    r = ath[ath["name"].str.contains(texte.strip(), case=False, na=False, regex=False)].head(50)
    choix = [(f"{n} ({c})", int(code))
             for n, c, code in zip(r["name"], r["country_code"], r["code"])]
    return gr.update(choices=choix, value=None)


def nettoyer_texte(x):
    if pd.isna(x):
        return "Non communiqué"
    txt = re.sub(r"<[^>]+>", " · ", str(x))      # remplace les balises HTML (<br>...)
    txt = re.sub(r"(\s*·\s*)+", " · ", txt).strip(" ·")
    return html.escape(txt) or "Non communiqué"


def liste_evenements(x):
    try:
        return json.loads(x)
    except Exception:
        return []


def profil(code):
    if code is None:
        return "<p style='color:#666'>Tape un nom dans la recherche, puis choisis un athlète dans la liste.</p>"

    ligne = ath[ath["code"] == code]
    if ligne.empty:
        return "<p>Athlète introuvable.</p>"
    r = ligne.iloc[0]

    nom = html.escape(str(r["name"]))
    initiales = "".join(p[0] for p in str(r["name"]).split()[:2]).upper()
    taille = f"{r['height']:.0f} cm" if r["taille_connue"] == 1 else "Non communiquée"
    evenements = ", ".join(html.escape(e) for e in liste_evenements(r["events"])) or "Non communiqué"

    med = medallists[medallists["code_athlete"] == code]
    if med.empty:
        medailles = "Pas de médaille"
    else:
        icones = {"Gold Medal": "🥇", "Silver Medal": "🥈", "Bronze Medal": "🥉"}
        medailles = "<br>".join(
            f"{icones.get(t, '🏅')} {html.escape(str(e))}"
            for t, e in zip(med["medal_type"], med["event"]))

    return f"""
    <div style="max-width:620px;border:1px solid #dde3ef;border-radius:14px;padding:20px;
                background:#f4f6fb;color:#1a1a1a;font-family:sans-serif">
      <div style="display:flex;align-items:center;gap:16px">
        <div style="width:72px;height:72px;border-radius:50%;background:#2b59c3;color:white;
                    display:flex;align-items:center;justify-content:center;
                    font-size:26px;font-weight:700">{html.escape(initiales)}</div>
        <div>
          <div style="font-size:22px;font-weight:700">{nom}</div>
          <div style="color:#555">{html.escape(str(r['country']))} ({html.escape(str(r['country_code']))})</div>
        </div>
      </div>
      <hr style="border:none;border-top:1px solid #dde3ef;margin:14px 0">
      <table style="width:100%;border-collapse:collapse;color:#1a1a1a">
        <tr><td><b>Discipline</b></td><td>{html.escape(str(r['discipline']))}</td></tr>
        <tr><td><b>Genre</b></td><td>{html.escape(str(r['gender']))}</td></tr>
        <tr><td><b>Âge</b></td><td>{r['age']:.0f} ans</td></tr>
        <tr><td><b>Taille</b></td><td>{taille}</td></tr>
        <tr><td><b>Épreuves</b></td><td>{evenements}</td></tr>
        <tr><td><b>Entraîneur</b></td><td>{nettoyer_texte(r['coach'])}</td></tr>
        <tr><td><b>Résultat</b></td><td>{medailles}</td></tr>
      </table>
    </div>"""

def onglet3(pays, sports, types):
    a, _ = filtrer(pays, sports, types)
    if a.empty:
        vide = px.scatter(title="Aucune donnée pour ces filtres")
        return vide, vide

    violin = px.violin(a, x="gender", y="age", color="gender", box=True, points=False,
                       labels={"gender": "Genre", "age": "Âge"},
                       title="Distribution des âges par genre")
    violin.update_layout(showlegend=False)

    genre = a["gender"].value_counts().reset_index()
    genre.columns = ["Genre", "Athlètes"]
    camembert = px.pie(genre, names="Genre", values="Athlètes", hole=0.5,
                       title="Répartition par genre")
    return violin, camembert


# ---------- Onglet 4 ----------
COORDS = {  # mot-clé (minuscules) : (latitude, longitude)
    "aquatics": (48.9255, 2.3568), "bercy": (48.8386, 2.3786),
    "bordeaux": (44.8978, -0.5617), "champ-de-mars": (48.8547, 2.2977),
    "champs-de-mars": (48.8547, 2.2977), "chateauroux": (46.8157, 1.7220),
     "eiffel": (48.8584, 2.2945),
    "elancourt": (48.7769, 1.9961), "élancourt": (48.7769, 1.9961),
    "geoffroy": (45.4608, 4.3906), "grand palais": (48.8661, 2.3125),
    "hotel de ville": (48.8566, 2.3522), "hôtel de ville": (48.8566, 2.3522),
    "invalides": (48.8559, 2.3126), "golf": (48.7547, 2.0753),
    "lyon": (45.7653, 4.9822), "marina": (43.2768, 5.3550),
    "marseille": (43.2699, 5.3959), "nantes": (47.2559, -1.5253),
    "nice": (43.7050, 7.1927), "lille": (50.6119, 3.1305),
    "pierre mauroy": (50.6119, 3.1305), "défense": (48.8957, 2.2294),
    "defense": (48.8957, 2.2294), "parc des princes": (48.8414, 2.2530),
    "alexandre": (48.8638, 2.3135), "roland": (48.8470, 2.2531),
    "south paris": (48.8307, 2.2874), "stade de france": (48.9245, 2.3601),
    "bmx": (48.7869, 2.0477), "velodrome": (48.7860, 2.0340),
    "vélodrome": (48.7860, 2.0340), "teahupo": (-17.8470, -149.2670),
    "trocadéro": (48.8616, 2.2893), "trocadero": (48.8616, 2.2893),
    "vaires": (48.8689, 2.6459), "versailles": (48.8049, 2.1204),
    "yves": (48.9302, 2.2486), "chapelle": (48.8977, 2.3589),
    "bourget": (48.9430, 2.4220), "saint-denis": (48.9245, 2.3601),
    "la concorde": (48.8656, 2.3212), "concorde": (48.8656, 2.3212),    "north paris": (48.9660, 2.5160),
    "paris": (48.8566, 2.3522),    "champ de mars": (48.8556, 2.2986),
    "beaujoire": (47.2560, -1.5254),
}

def coords_de(nom):
    n = str(nom).lower()
    for mot, (lat, lon) in COORDS.items():
        if mot in n:
            return lat, lon
    return None, None

venues[["lat", "lon"]] = venues["venue"].apply(lambda v: pd.Series(coords_de(v)))
print("Sites sans coordonnées :", venues.loc[venues["lat"].isna(), "venue"].tolist())


venues["sports_liste"] = venues["sports"].apply(lambda x: json.loads(x.replace("'", '"'))
                                                if isinstance(x, str) else [])

schedules["start_date"] = pd.to_datetime(schedules["start_date"], errors="coerce", utc=True)
schedules["end_date"] = pd.to_datetime(schedules["end_date"], errors="coerce", utc=True)
SCHEDULE_OK = schedules.dropna(subset=["start_date", "end_date", "discipline"])


def onglet4(pays, sports, types):
    s = SCHEDULE_OK
    v = venues.dropna(subset=["lat"])
    if sports:
        s = s[s["discipline"].isin(sports)]
        v = v[v["sports_liste"].apply(lambda L: any(x in sports for x in L))]

    if s.empty:
        gantt = px.scatter(title="Aucune épreuve pour ces filtres")
    else:
        g = (s.groupby("discipline")
             .agg(Début=("start_date", "min"), Fin=("end_date", "max"))
             .reset_index().sort_values("Début"))
        gantt = px.timeline(g, x_start="Début", x_end="Fin", y="discipline",
                            color="discipline", title="Calendrier par discipline",
                            labels={"discipline": "Discipline"})
        gantt.update_yaxes(autorange="reversed")
        gantt.update_layout(showlegend=False, height=max(450, 22 * len(g)))

    if v.empty:
        carte = px.scatter(title="Aucun site pour ces filtres")
    else:
        v = v.copy()
        v["Sports"] = v["sports_liste"].apply(lambda L: ", ".join(L))
        carte = px.scatter_map(v, lat="lat", lon="lon", hover_name="venue",
                               hover_data={"Sports": True, "lat": False, "lon": False},
                               zoom=5, height=550, title="Sites de compétition")
        carte.update_traces(marker=dict(size=14, color="#2b59c3"))
        carte.update_layout(map_style="open-street-map", margin=dict(l=0, r=0, t=40, b=0))
    return gantt, carte

# ---------- Onglet IA ----------
FEATURES = ["age", "height", "taille_connue", "nb_athletes_pays",
            "gender", "discipline", "country_code"]
GROUPES = {  # variables regroupées pour l'explication
    "Âge": ["age"],
    "Taille": ["height", "taille_connue"],
    "Genre": ["gender"],
    "Sport": ["discipline"],
    "Pays (et taille de sa délégation)": ["country_code", "nb_athletes_pays"],
}

modele = joblib.load("model/model.pkl")
NB_PAYS = ath.groupby("country_code")["nb_athletes_pays"].first().to_dict()
PAYS_ML = sorted(NB_PAYS)
REF = ath[FEATURES].sample(200, random_state=0).reset_index(drop=True)

# Monitoring W&B (un projet séparé de l'entraînement)
try:
    RUN = wandb.init(project="paris2024-monitoring", job_type="inference",
                     name="gradio-app" ,
                     settings=wandb.Settings(init_timeout=30))
except Exception as e:
    print("W&B indisponible, le monitoring est désactivé :", e)
    RUN = None

PROBAS = []                     # toutes les probabilités prédites
FB = {"pos": 0, "total": 0}     # compteur de feedback


def log_wandb(donnees):
    if RUN is None:
        return
    try:
        RUN.log(donnees)
    except Exception as e:
        print("Erreur W&B :", e)


def explication(ligne, proba):
    """Effet de chaque groupe de variables sur la probabilité (en points de %)."""
    blocs = []
    for cols in GROUPES.values():
        b = pd.concat([ligne] * len(REF), ignore_index=True)
        b[cols] = REF[cols].values
        blocs.append(b)
    probas = modele.predict_proba(pd.concat(blocs, ignore_index=True))[:, 1]
    moyennes = probas.reshape(len(GROUPES), len(REF)).mean(axis=1)
    df = pd.DataFrame({"Variable": list(GROUPES),
                       "Effet": (proba - moyennes) * 100})
    df["Sens"] = df["Effet"].apply(lambda x: "Augmente" if x >= 0 else "Diminue")
    df = df.reindex(df["Effet"].abs().sort_values().index)
    fig = px.bar(df, x="Effet", y="Variable", orientation="h", color="Sens",
                 color_discrete_map={"Augmente": "#2e9e5b", "Diminue": "#d64545"},
                 text=df["Effet"].map(lambda x: f"{x:+.1f}"),
                 labels={"Effet": "Effet sur la probabilité (points de %)"},
                 title="Ce qui pousse la prédiction vers le haut ou le bas")
    fig.update_layout(showlegend=False)
    return fig


def predire(age, taille, genre, sport, pays):
    if not (sport and pays and genre):
        return None, "⚠️ Choisis un genre, un sport et un pays.", None, None

    t0 = time.perf_counter()
    ligne = pd.DataFrame([{
        "age": float(age), "height": float(taille), "taille_connue": 1,
        "nb_athletes_pays": NB_PAYS[pays],
        "gender": genre, "discipline": sport, "country_code": pays,
    }])[FEATURES]
    proba = float(modele.predict_proba(ligne)[0, 1])
    t1 = time.perf_counter()
    fig = explication(ligne, proba)
    t2 = time.perf_counter()

    if proba >= 0.5:
        verdict = "🥇 **Médaille probable**"
    elif proba >= 0.25:
        verdict = "🤔 **Médaille possible**"
    else:
        verdict = "❌ **Médaille peu probable**"
    verdict += (f" ({proba:.0%}). Pour comparaison, {ath['a_medaille'].mean():.1%} "
                "des athlètes de Paris 2024 ont décroché une médaille.")

    etat = {"proba": proba, "sport": sport, "pays": pays}
    PROBAS.append(proba)
    log_wandb({"proba": proba, "prediction": int(proba >= 0.5),
               "proba_distribution": wandb.Histogram(PROBAS),
               "nb_predictions": len(PROBAS),
               "latence_prediction_ms": (t1 - t0) * 1000,
               "latence_totale_ms": (t2 - t0) * 1000,
               "age": float(age), "height": float(taille),
               "gender": genre, "sport": sport, "pays": pays})
    return {"Médaille": proba, "Pas de médaille": 1 - proba}, verdict, fig, etat


def feedback(valeur, etat):
    if not etat:
        return "Fais d'abord une prédiction."
    FB["total"] += 1
    FB["pos"] += valeur
    log_wandb({"feedback": valeur, "feedback_proba": etat["proba"],
               "feedback_sport": etat["sport"],
               "taux_feedback_positif": FB["pos"] / FB["total"]})
    return "Merci pour ton retour ! 🙏"


# ---------- Interface ----------
with gr.Blocks(title="Paris 2024") as demo:
    gr.Markdown("# 🏅 Paris 2024, tableau de bord")

    with gr.Row():
        f_pays = gr.Dropdown(PAYS, multiselect=True, label="Pays (NOC)")
        f_sport = gr.Dropdown(SPORTS, multiselect=True, label="Sport")
        f_medal = gr.CheckboxGroup(MEDAILLES, value=MEDAILLES, label="Type de médaille")

    filtres = [f_pays, f_sport, f_medal]

    with gr.Tabs():
        with gr.Tab("Vue d'ensemble"):
            kpi_html = gr.HTML()
            with gr.Row():
                donut_plot = gr.Plot()
                top_plot = gr.Plot()
            sorties1 = [kpi_html, donut_plot, top_plot]
            for f in filtres:
                f.change(onglet1, filtres, sorties1)
            demo.load(onglet1, filtres, sorties1)

        with gr.Tab("Global & Continental"):
            carte_plot = gr.Plot()
            with gr.Row():
                sun_plot = gr.Plot()
                comp_plot = gr.Plot()
            sorties2 = [carte_plot, sun_plot, comp_plot]
            for f in filtres:
                f.change(onglet2, filtres, sorties2)
            demo.load(onglet2, filtres, sorties2)

        with gr.Tab("Athlètes"):
            gr.Markdown("### 🔎 Profil d'un athlète")
            with gr.Row():
                recherche = gr.Textbox(label="Rechercher (nom de famille ou prénom)",
                                       placeholder="ex. MARCHAND, BILES, DUPLANTIS...")
                choix_ath = gr.Dropdown(choices=[], label="Résultats")
            carte_profil = gr.HTML(profil(None))
            recherche.change(chercher, recherche, choix_ath)
            choix_ath.change(profil, choix_ath, carte_profil)

            gr.Markdown("### 📊 Statistiques (selon les filtres globaux)")
            with gr.Row():
                violin_plot = gr.Plot()
                genre_plot = gr.Plot()
            sorties3 = [violin_plot, genre_plot]
            for f in filtres:
                f.change(onglet3, filtres, sorties3)
            demo.load(onglet3, filtres, sorties3)
        with gr.Tab("Compétition & Calendrier"):
            gantt_plot = gr.Plot()
            carte_sites = gr.Plot()
            sorties4 = [gantt_plot, carte_sites]
            for f in filtres:
                f.change(onglet4, filtres, sorties4)
            demo.load(onglet4, filtres, sorties4) 

        with gr.Tab("🤖 IA"):
            gr.Markdown("### Un athlète avec ces caractéristiques obtient-il une médaille ?")
            with gr.Row():
                with gr.Column():
                    i_age = gr.Slider(12, 65, value=27, step=1, label="Âge")
                    i_taille = gr.Slider(140, 222, value=178, step=1, label="Taille (cm)")
                    i_genre = gr.Radio(["Female", "Male"], value="Female", label="Genre")
                    i_sport = gr.Dropdown(SPORTS, value="Fencing", label="Sport")
                    i_pays = gr.Dropdown(PAYS_ML, value="FRA", label="Pays")
                    b_pred = gr.Button("Prédire", variant="primary")
                with gr.Column():
                    o_label = gr.Label(label="Probabilité", num_top_classes=2)
                    o_verdict = gr.Markdown()
            o_expl = gr.Plot()

            gr.Markdown("### Cette prédiction te semble-t-elle utile ?")
            with gr.Row():
                b_up = gr.Button("👍")
                b_down = gr.Button("👎")
            o_fb = gr.Markdown()
            etat = gr.State(None)

            b_pred.click(predire, [i_age, i_taille, i_genre, i_sport, i_pays],
                         [o_label, o_verdict, o_expl, etat])
            b_up.click(lambda e: feedback(1, e), etat, o_fb)
            b_down.click(lambda e: feedback(0, e), etat, o_fb)  
if __name__ == "__main__":
        demo.launch(share=True, show_error=True)



   
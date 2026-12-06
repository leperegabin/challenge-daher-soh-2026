"""Variables du modèle LightGBM (challenge Daher 2026).

Ce fichier sert à l'entraînement (paires.py) ET à la soumission (submission.py) :
chaque variable est définie à un seul endroit et ne lit que l'historique de la
cellule jusqu'à l'origine incluse (les 27 caractéristiques du challenge).
Justifications physiques : physique_batteries/recettes_variables.md.

Modèle hybride :
    SoH(e_t) = s* - chute_ref * q
    s*, e*     : SoH et EFC du dernier check-up connu
    h          : e_t - e*  (horizon compté depuis le dernier check-up)
    chute_ref  : r0 * phi * h, la chute prévue par une loi en racine de l'EFC
    r0         : pente de perte récente (4 derniers CU), plancher PENTE_MIN
    phi        : ralentissement prévu par la loi en racine (phi <= 1)
    q          : correction apprise par LightGBM (vaut 1 si la référence est exacte)
"""
import numpy as np

FEATURES = [
    "EFC", "age_days", "v_mean", "v_std", "i_mean", "i_std", "i_rms", "t_mean", "t_min",
    "t_max", "t_delta", "soc_mean", "soc_std", "soc_delta", "rest_fraction", "charge_Ah",
    "discharge_Ah", "max_rest_hours", "duration_hours", "delta_EFC",
    "high_soc_hours_cumulative", "hot_hours_cumulative", "cold_hours_cumulative",
    "high_c_rate_hours_cumulative", "has_cu", "soh_last_cu", "EFC_last_cu",
]

PENTE_MIN = 0.002        # pente minimale (points de SoH par EFC)
N_CU_PENTE = 4           # check-ups utilisés pour la pente récente
H_MIN = 1.0              # horizon minimal (EFC)
N_DEBUT = 150            # lignes normales du début, pour décrire la condition d'essai
N_REF, N_REC = 50, 20    # lignes du début et de la fin, pour les dérives de santé
EA_SUR_R = 50000.0 / 8.314   # énergie d'activation de la SEI divisée par R (K)
PHI_MIN = 0.05

# Variables d'origine (une valeur par origine)
VAR_ORIGINE = [
    # check-ups
    "s_star", "e_star", "n_cu", "s_premier", "perte_depuis_1er", "pente_recente", "pente_2",
    "pente_globale", "acceleration", "detecteur_genou", "p_racine", "efc_entre_cu",
    "jours_entre_cu", "anciennete_cu", "anciennete_cu_jours",
    # condition d'essai (début de vie)
    "capacite", "t_bain", "t_moy", "h_par_efc", "repos", "soc_moy", "soc_sd", "v_sd", "c_rms",
    "i_haut_C", "i_bas_C", "bain_cls", "c_charge", "c_decharge", "soc_bas", "soc_haut",
    "est_profil", "indice_depot", "n_normales",
    # usage récent et dérives de santé
    "t_recent", "c_rms_recent", "soc_recent", "derive_h_efc", "derive_v_std", "derive_i_rms",
    # compteurs cumulés de Daher, rapportés à l'âge
    "part_froid", "part_chaud", "part_soc_haut", "part_c_haut",
    # temps
    "age_origine", "efc_origine", "jours_par_efc",
    # pente de référence
    "r0",
]

# Variables qui dépendent de la cible (une valeur par couple origine-cible)
VAR_CIBLE = ["h", "h_origine", "phi", "h_sur_e", "chute_ref", "s_ref", "h_jours", "dose_calend"]

# Variables tirées des cellules jumelles du train (même condition d'essai, domaine A)
CONDITION = ["bain_cls", "c_charge", "c_decharge", "soc_bas", "soc_haut", "est_profil"]
VAR_JUMEAUX = ["jum_n", "jum_chute_soh", "jum_chute_echelle", "jum_chute_efc",
               "jum_ratio_soh", "jum_ratio_echelle", "jum_ratio_efc", "jum_couverture",
               "jum_log_kappa",
               # genou des jumelles (charnière ajustée sur leur trajectoire complète)
               "jum_genou_part", "jum_genou_ecart", "jum_genou_reste", "jum_genou_apres",
               "jum_genou_pente", "jum_genou_rapport", "jum_genou_apres_propre",
               "jum_genou_surplus", "jum_genou_surplus_jum",
               # jumelles recalées sur la vitesse récente de la cellule
               "jum_log_rho", "jum_chute_vitesse", "jum_ratio_vitesse",
               "jum_genou_apres_vitesse", "jum_genou_surplus_vitesse"]
# calculées dans matrice() (elles utilisent r0 ou chute_ref) ; les autres par Jumeaux
JUM_DERIVEES = ["jum_ratio_soh", "jum_ratio_echelle", "jum_ratio_efc",
                "jum_genou_apres_propre", "jum_genou_surplus", "jum_genou_surplus_jum",
                "jum_ratio_vitesse", "jum_genou_surplus_vitesse"]
JUM_BRUTES = [c for c in VAR_JUMEAUX if c not in JUM_DERIVEES]

COLONNES = VAR_ORIGINE + VAR_CIBLE + VAR_JUMEAUX
COL_JUMEAUX = [COLONNES.index(c) for c in VAR_JUMEAUX]


# ----------------------------------------------------------------------------
# Outils
# ----------------------------------------------------------------------------
def tableau(history_df):
    """DataFrame d'historique -> dict de tableaux numpy (float64)."""
    return {c: history_df[c].to_numpy(dtype=float, na_value=np.nan) for c in FEATURES}


def mediane(x):
    x = x[np.isfinite(x)]
    return float(np.median(x)) if x.size else np.nan


def pente(e, s):
    """Pente de perte (points de SoH par EFC, positive si le SoH baisse)."""
    if len(e) < 2 or np.ptp(e) <= 0:
        return np.nan
    return float(-np.polyfit(e, s, 1)[0])


def pente_racine(e):
    """Pente de la régression de sqrt(e) sur e (pour le facteur phi)."""
    if len(e) < 2 or np.ptp(e) <= 0:
        return np.nan
    return float(np.polyfit(e, np.sqrt(np.maximum(e, 0.0)), 1)[0])


def pente_reference(n_cu, pente_recente, pente_pop):
    """Pente r0 : pente récente de la cellule si >= 3 CU, sinon pente de population."""
    n_cu = np.asarray(n_cu, dtype=float)
    p = np.asarray(pente_recente, dtype=float)
    propre = (n_cu >= 3) & np.isfinite(p)
    return np.where(propre, np.maximum(np.where(propre, p, 0.0), PENTE_MIN), pente_pop)


def genou_trajectoire(e, s, part_debut=0.1, n_noeuds=40, rapport_min=1.5, ecart_min=0.005,
                      n_min=8):
    """Genou d'une trajectoire complète SoH(EFC) d'une cellule du train (jumelle).

    Ajustement « charnière » s = a - b1 e - b2 max(0, e - e_k) par moindres carrés, sans
    les premiers 10 % de l'EFC (chute rapide du début de vie), e_k parmi 40 quantiles de
    l'EFC. Genou retenu si la pente après e_k vaut au moins 1,5 fois la pente avant et la
    dépasse d'au moins 0,005 point/EFC.
    Renvoie (EFC du genou, SoH au genou, pente avant, pente après) ou None."""
    e, s = np.asarray(e, float), np.asarray(s, float)
    garde = e >= part_debut * np.max(e)
    e, s = e[garde], s[garde]
    if e.size < n_min:
        return None
    meilleur = None
    for ek in np.quantile(e, np.linspace(0.05, 0.95, n_noeuds)):
        A = np.column_stack([np.ones_like(e), e, np.maximum(0.0, e - ek)])
        coef = np.linalg.lstsq(A, s, rcond=None)[0]
        sse = float(np.sum((A @ coef - s) ** 2))
        if meilleur is None or sse < meilleur[0]:
            meilleur = (sse, float(ek), coef)
    _, ek, (a, b1, b2) = meilleur
    avant, apres = -float(b1), -float(b1 + b2)
    if apres > rapport_min * max(avant, 1e-4) and apres - avant > ecart_min:
        return ek, float(a + b1 * ek), avant, apres
    return None


# ----------------------------------------------------------------------------
# 1. Grandeurs ligne par ligne (causales : une ligne ne lit qu'elle-même et la précédente)
# ----------------------------------------------------------------------------
def preparer_lignes(T):
    n = len(T["EFC"])
    efc_cu = T["EFC_last_cu"]
    nouveau_cu = np.zeros(n, bool)
    if n > 1:
        avant, apres = efc_cu[:-1], efc_cu[1:]
        apparu = ~np.isfinite(avant) & np.isfinite(apres)
        augmente = np.isfinite(avant) & np.isfinite(apres) & (apres > avant)
        nouveau_cu[1:] = apparu | augmente

    dE = T["delta_EFC"]
    with np.errstate(divide="ignore", invalid="ignore"):
        cap = np.where(dE > 0.5, (T["charge_Ah"] + T["discharge_Ah"]) / (2 * dE), np.nan)
        h_efc = np.where(dE > 0.5, T["duration_hours"] / dE, np.nan)

        # Deux courants (charge, décharge) tels que :
        #   Qc/Ic + Qd/Id = durée active   et   Qc*Ic + Qd*Id = i_rms^2 * durée
        a, b = T["charge_Ah"], T["discharge_Ah"]
        D = T["duration_hours"]
        Tact = D * (1 - T["rest_fraction"])
        S = T["i_rms"] ** 2 * D
        qa, qb, qc = S * a, b * b - a * a - S * Tact, a * Tact
        disc = qb * qb - 4 * qa * qc
        ok = (qa > 0) & (b > 0) & (disc >= 0) & np.isfinite(disc)
        r = np.sqrt(np.where(ok, disc, 0.0))
        x1 = np.where(ok, (-qb - r) / (2 * qa), np.nan)
        x2 = np.where(ok, (-qb + r) / (2 * qa), np.nan)
        v1 = (x1 > 0) & (Tact - a * x1 > 0)
        v2 = (x2 > 0) & (Tact - a * x2 > 0)
        x = np.where(v1, x1, np.where(v2, x2, np.nan))
        y = (Tact - a * x) / b
        i1, i2 = 1 / x, 1 / y
        i_haut, i_bas = np.fmax(i1, i2), np.fmin(i1, i2)

    normal = (~nouveau_cu) & (dE > 0.8) & (dE < 1.2)
    incident = (T["age_days"] >= 46.0) & (T["age_days"] <= 49.5)
    return dict(nouveau_cu=nouveau_cu, cap=cap, h_efc=h_efc, i_haut=i_haut, i_bas=i_bas,
                normal=normal, incident=incident)


# ----------------------------------------------------------------------------
# 2. Variables d'origine
# ----------------------------------------------------------------------------
def classer_condition(t_bain, i_haut_C, i_bas_C, h_par_efc, repos, soc_moy, soc_sd, v_sd):
    """Condition d'essai du domaine A (seuils validés sur les 115 cellules du train).

    Renvoie (bain, C_charge, C_decharge, soc_bas, soc_haut, est_profil)."""
    if not np.isfinite(t_bain):
        return (np.nan,) * 6
    bain = 0 if t_bain < 6 else 10 if t_bain < 18 else 25 if t_bain < 32 else 40
    if np.isfinite(h_par_efc) and h_par_efc > 8.5:                 # WLTP complet
        return bain, 1 / 3, np.nan, 10, (90 if soc_sd < 0.25 else 100), 1
    if np.isfinite(repos) and repos > 0.3:                          # autoroute
        return bain, 5 / 3, np.nan, 10, 90, 1
    if not (np.isfinite(i_haut_C) and np.isfinite(i_bas_C)):
        return bain, np.nan, np.nan, np.nan, np.nan, 0
    if i_haut_C < 0.6:
        cc, cd = 1 / 3, 1 / 3
    elif i_haut_C < 1.12 and i_bas_C < 0.4:
        cc, cd = 1 / 3, 1.0
    elif i_haut_C < 1.45:
        cc, cd = 1.0, 1.0
    else:
        cc, cd = 5 / 3, 1.0
    if soc_moy - soc_sd < 0.255 or v_sd > 0.43:
        bas, haut = 0, 100
    elif soc_sd < 0.255:
        bas, haut = 10, 90
    else:
        bas, haut = 10, 100
    return bain, cc, cd, bas, haut, 0


def variables_origine(T, L, o, pente_pop=np.nan):
    """Variables de l'origine o (lignes 0..o de l'historique)."""
    fin = o + 1
    V = {}

    # --- check-ups distincts connus à l'origine -------------------------------
    e_all, s_all = T["EFC_last_cu"][:fin], T["soh_last_cu"][:fin]
    ok = np.isfinite(e_all) & np.isfinite(s_all)
    e_all, s_all, j_all = e_all[ok], s_all[ok], np.flatnonzero(ok)
    if e_all.size:
        garde = np.r_[True, np.diff(e_all) != 0]
        e_cu, s_cu, j_cu = e_all[garde], s_all[garde], j_all[garde]
    else:
        e_cu = s_cu = np.array([])
        j_cu = np.array([], dtype=int)
    n_cu = len(e_cu)
    age = T["age_days"][:fin]
    efc_origine = float(T["EFC"][o])
    if n_cu:
        s_star, e_star = float(s_cu[-1]), float(e_cu[-1])
        age_cu = age[j_cu]                     # âge de la ligne où chaque CU apparaît
    else:
        s_star, e_star, age_cu = 100.0, 0.0, np.array([])

    p_rec = pente(e_cu[-N_CU_PENTE:], s_cu[-N_CU_PENTE:])
    p_glob = pente(e_cu, s_cu)
    p_rac = pente_racine(e_cu[-N_CU_PENTE:]) if n_cu >= 3 else np.nan
    V.update(
        s_star=s_star, e_star=e_star, n_cu=n_cu,
        s_premier=float(s_cu[0]) if n_cu else np.nan,
        perte_depuis_1er=float(s_cu[0] - s_star) if n_cu else np.nan,
        pente_recente=p_rec, pente_2=pente(e_cu[-2:], s_cu[-2:]), pente_globale=p_glob,
        acceleration=(p_rec / p_glob if np.isfinite(p_rec) and np.isfinite(p_glob)
                      and p_glob > 1e-4 else np.nan),
        p_racine=p_rac,
        efc_entre_cu=float(np.median(np.diff(e_cu))) if n_cu >= 2 else np.nan,
        jours_entre_cu=float(np.median(np.diff(age_cu))) if n_cu >= 3 else np.nan,
        anciennete_cu=efc_origine - e_star,
        anciennete_cu_jours=float(age[-1] - age_cu[-1]) if n_cu else np.nan,
    )
    V["r0"] = float(pente_reference(n_cu, p_rec, pente_pop))
    # détecteur de genou : pente récente / pente prévue par une loi en racine
    # ajustée sur les CU antérieurs aux N_CU_PENTE derniers
    V["detecteur_genou"] = np.nan
    if n_cu >= N_CU_PENTE + 3 and np.isfinite(p_rac) and np.isfinite(p_rec):
        ea, sa = e_cu[:-N_CU_PENTE], s_cu[:-N_CU_PENTE]
        if np.ptp(np.sqrt(ea)) > 0:
            b = -np.polyfit(np.sqrt(ea), sa, 1)[0]
            r_racine = b * p_rac
            if r_racine > 1e-4:
                V["detecteur_genou"] = p_rec / r_racine

    # --- condition d'essai, sur les premières lignes normales -----------------
    cap_tout = mediane(L["cap"][:fin])
    V["capacite"] = cap_tout
    domaine_a = bool(np.isfinite(cap_tout) and 2.8 <= cap_tout <= 3.2)
    normal = L["normal"][:fin] & ~(L["incident"][:fin] & domaine_a)
    idx = np.flatnonzero(normal)
    if idx.size == 0:
        idx = np.arange(fin)
    debut = idx[:N_DEBUT]
    V["n_normales"] = float(min(np.count_nonzero(normal), N_DEBUT))
    cap = cap_tout if np.isfinite(cap_tout) and cap_tout > 0 else np.nan
    V.update(
        t_bain=mediane(T["t_min"][debut]), t_moy=mediane(T["t_mean"][debut]),
        h_par_efc=mediane(L["h_efc"][debut]), repos=mediane(T["rest_fraction"][debut]),
        soc_moy=mediane(T["soc_mean"][debut]), soc_sd=mediane(T["soc_std"][debut]),
        v_sd=mediane(T["v_std"][debut]), c_rms=mediane(T["i_rms"][debut]) / cap,
        i_haut_C=mediane(L["i_haut"][debut]) / cap, i_bas_C=mediane(L["i_bas"][debut]) / cap,
    )
    if domaine_a:
        bain, cc, cd, bas, haut, prof = classer_condition(
            V["t_bain"], V["i_haut_C"], V["i_bas_C"], V["h_par_efc"], V["repos"],
            V["soc_moy"], V["soc_sd"], V["v_sd"])
    else:
        bain = cc = cd = bas = haut = prof = np.nan
    V.update(bain_cls=bain, c_charge=cc, c_decharge=cd, soc_bas=bas, soc_haut=haut,
             est_profil=prof)
    c_ch = cc if np.isfinite(cc) else V["i_haut_C"]
    t_ref = bain if np.isfinite(bain) else V["t_bain"]
    haut_100 = 1.0 if (np.isfinite(haut) and haut == 100) else 0.0
    V["indice_depot"] = (c_ch * 2.0 ** ((25.0 - t_ref) / 10.0) * (1.0 + haut_100)
                         if np.isfinite(c_ch) and np.isfinite(t_ref) else np.nan)

    # --- usage récent et dérives de santé ------------------------------------
    rec, ref = idx[-N_REC:], idx[:N_REF]
    if idx.size < N_REF + N_REC:
        moitie = max(idx.size // 2, 1)
        ref, rec = idx[:moitie], idx[moitie:]
    V.update(t_recent=mediane(T["t_mean"][rec]) if rec.size else np.nan,
             c_rms_recent=mediane(T["i_rms"][rec]) / cap if rec.size else np.nan,
             soc_recent=mediane(T["soc_mean"][rec]) if rec.size else np.nan)
    if idx.size >= 10 and rec.size and ref.size:
        h_ref, h_rec = mediane(L["h_efc"][ref]), mediane(L["h_efc"][rec])
        i_ref, i_rec = mediane(T["i_rms"][ref]), mediane(T["i_rms"][rec])
        V["derive_h_efc"] = h_rec / h_ref if h_ref > 0 else np.nan
        V["derive_v_std"] = mediane(T["v_std"][rec]) - mediane(T["v_std"][ref])
        V["derive_i_rms"] = i_rec / i_ref if i_ref > 0 else np.nan
    else:
        V["derive_h_efc"], V["derive_v_std"], V["derive_i_rms"] = 1.0, 0.0, 1.0

    # --- compteurs cumulés et temps ------------------------------------------
    heures = max(float(T["age_days"][o]) * 24.0, 1e-6)
    V.update(
        part_froid=T["cold_hours_cumulative"][o] / heures,
        part_chaud=T["hot_hours_cumulative"][o] / heures,
        part_soc_haut=T["high_soc_hours_cumulative"][o] / heures,
        part_c_haut=T["high_c_rate_hours_cumulative"][o] / heures,
        age_origine=float(T["age_days"][o]), efc_origine=efc_origine,
    )
    jpe = V["h_par_efc"] / 24.0 if np.isfinite(V["h_par_efc"]) else np.nan
    if not np.isfinite(jpe) and efc_origine > 0:
        jpe = float(T["age_days"][o]) / efc_origine
    V["jours_par_efc"] = jpe
    return V


# ----------------------------------------------------------------------------
# 3. Variables de cible et matrice du modèle
# ----------------------------------------------------------------------------
def matrice(V, e_t, J=None):
    """Matrice du modèle pour des couples (origine, cible).

    V : dict des variables d'origine ; chaque valeur est un scalaire (une seule
        origine) ou un tableau de même longueur que e_t (une origine par couple).
    J : dict des variables des jumeaux (tableaux de longueur len(e_t)), ou None.
    Renvoie (X, s_star, chute_ref) : X a les colonnes COLONNES (float32)."""
    e_t = np.atleast_1d(np.asarray(e_t, dtype=float))
    m = e_t.shape[0]

    def col(c):
        return np.broadcast_to(np.asarray(V[c], dtype=float), (m,))

    e_star, s_star, r0, n_cu, p_rac = (col(c) for c in
                                       ("e_star", "s_star", "r0", "n_cu", "p_racine"))
    h = np.maximum(e_t - e_star, H_MIN)
    e0 = np.maximum(e_star, 1.0)
    propre = (n_cu >= 3) & np.isfinite(p_rac) & (p_rac > 0)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        phi_cell = (np.sqrt(e0 + h) - np.sqrt(e0)) / (h * np.where(propre, p_rac, 1.0))
        phi_pop = 2.0 / (1.0 + np.sqrt(1.0 + h / e0))
        phi = np.clip(np.where(propre, phi_cell, phi_pop), PHI_MIN, 1.0)
        chute_ref = r0 * np.where(n_cu >= 3, phi, 1.0) * h

        h_jours = h * col("jours_par_efc")
        t_age = np.maximum(col("age_origine"), 0.0)
        bain = col("bain_cls")
        t_k = np.where(np.isfinite(bain), bain, col("t_moy"))
        arrh = np.exp(-EA_SUR_R * (1.0 / (t_k + 273.15) - 1.0 / 298.15))
        dose = arrh * (np.sqrt(t_age + h_jours) - np.sqrt(t_age))

    cible = dict(h=h, h_origine=e_t - col("efc_origine"), phi=phi, h_sur_e=h / e0,
                 chute_ref=chute_ref, s_ref=s_star - chute_ref, h_jours=h_jours,
                 dose_calend=dose)
    if J is not None:
        cible.update(J)
        with np.errstate(divide="ignore", invalid="ignore"):
            for nom in ("soh", "echelle", "efc"):
                cible[f"jum_ratio_{nom}"] = J[f"jum_chute_{nom}"] / chute_ref
            # genou des jumelles vu avec la vitesse propre de la cellule : EFC pour
            # descendre jusqu'au SoH du genou à la pente r0, puis chute supplémentaire
            # si la cellule suit ensuite la pente après genou des jumelles
            r = np.maximum(r0, PENTE_MIN)
            avant_genou = np.maximum(J["jum_genou_ecart"], 0.0) / r
            cible["jum_genou_apres_propre"] = h - avant_genou
            exces = np.maximum(J["jum_genou_pente"] - r, 0.0)
            cible["jum_genou_surplus"] = exces * np.maximum(h - avant_genou, 0.0)
            cible["jum_genou_surplus_jum"] = exces * np.maximum(J["jum_genou_apres"], 0.0)
            cible["jum_ratio_vitesse"] = J["jum_chute_vitesse"] / chute_ref
            cible["jum_genou_surplus_vitesse"] = exces * np.maximum(
                J["jum_genou_apres_vitesse"], 0.0)
    X = np.empty((m, len(COLONNES)), dtype=np.float32)
    for k, c in enumerate(COLONNES):
        if c in cible:
            X[:, k] = cible[c]
        elif c in VAR_JUMEAUX:
            X[:, k] = np.nan
        else:
            X[:, k] = col(c)
    return X, np.array(s_star), chute_ref


# ----------------------------------------------------------------------------
# 4. Cellules jumelles (même condition d'essai dans le train)
# ----------------------------------------------------------------------------
def vitesse_cellule(V):
    """Pente récente de la cellule et largeur (EFC) de la fenêtre où elle est mesurée,
    pour recaler les jumelles sur la vitesse de la cellule (NaN si moins de 3 CU)."""
    n_cu = np.asarray(V["n_cu"], dtype=float)
    r = np.where(n_cu >= 3, np.asarray(V["pente_recente"], dtype=float), np.nan)
    w = np.minimum(n_cu - 1, N_CU_PENTE - 1) * np.asarray(V["efc_entre_cu"], dtype=float)
    return r, np.where(n_cu >= 3, w, np.nan)


def cle_condition(V):
    """Clé texte de la condition d'essai reconstruite ('' si non reconnue)."""
    vals = [float(V[c]) for c in CONDITION]
    if not np.isfinite(vals[0]):
        return ""
    return "|".join("nan" if not np.isfinite(x) else f"{x:.3f}" for x in vals)


class Jumeaux:
    """Trajectoires SoH(EFC) des cellules du train, rangées par condition d'essai.

    Pour une cellule au SoH s* (dernier CU, à l'EFC e*), chaque jumelle donne
    trois chutes prévues sur l'horizon h :
      - alignée sur le SoH   : f(e_j) - f(e_j + h), où f(e_j) = s*
      - alignée et étirée    : f(e_j) - f(e_j + kappa h), kappa = e_j / e*
      - alignée sur l'EFC    : f(e*) - f(e* + h)
    f est la trajectoire de la jumelle rendue non croissante ; au-delà de sa fin,
    elle est prolongée avec la pente de ses 100 derniers EFC.

    Genou des jumelles (calculé une fois, sur leur trajectoire complète) :
      - part   : part des jumelles qui ont un genou net
      - ecart  : s* - SoH du genou (positif : la cellule n'y est pas encore)
      - reste  : EFC de la jumelle entre le point aligné e_j et son genou
      - apres  : h - reste (positif : la cible tombe après le genou de la jumelle)
      - pente, rapport : pente après genou, et rapport pente après / pente avant
    (médianes sur les jumelles qui ont un genou).

    Recalage sur la vitesse : rho = pente récente de la cellule / pente de la jumelle
    sur la même largeur de fenêtre, juste avant e_j (borné entre 1/3 et 3). La cellule
    parcourt la trajectoire de la jumelle rho fois plus vite :
      - chute_vitesse       : f(e_j) - f(e_j + rho h)
      - genou_apres_vitesse : h - reste / rho."""

    def __init__(self, cellules, cles, efc, soh):
        self.par_cle = {}
        for cell, cle, e, s in zip(cellules, cles, efc, soh):
            e, s = np.asarray(e, float), np.minimum.accumulate(np.asarray(s, float))
            if not cle or e.size < 2:
                continue
            fin = e >= e[-1] - 100.0
            p = pente(e[fin], s[fin]) if fin.sum() >= 2 else np.nan
            p = max(p, 0.0) if np.isfinite(p) else 0.0
            g = genou_trajectoire(e, s)
            self.par_cle.setdefault(str(cle), []).append((str(cell), e, s, p, g))

    @staticmethod
    def _f(e, s, p, x):
        y = np.interp(x, e, s)
        return np.where(x > e[-1], s[-1] - p * (x - e[-1]), y)

    def _agreger(self, jumelles, s_star, e_star, h, vitesse=None):
        m = h.size
        out = {}
        soh_al, ech, efc_al, couv, lk = [], [], [], [], []
        g_ecart, g_reste, g_pente, g_rapport = [], [], [], []
        l_rho, ch_vit, g_reste_vit = [], [], []
        r_cell, fenetre = vitesse if vitesse is not None else (np.nan, np.nan)
        recaler = bool(np.isfinite(r_cell) and np.isfinite(fenetre) and fenetre > 0)
        for _, e, s, p, g in jumelles:
            if s_star >= s[0]:
                e_j = e[0]
            elif s_star < s[-1]:
                e_j = e[-1] + (s[-1] - s_star) / p if p > 0 else np.nan
            else:
                e_j = float(np.interp(-s_star, -s, e))
            if np.isfinite(e_j):
                f0 = self._f(e, s, p, np.array([e_j]))[0]
                soh_al.append(f0 - self._f(e, s, p, e_j + h))
                couv.append((e_j + h <= e[-1]).astype(float))
                if e_star >= 20.0 and e_j > 0:
                    kappa = e_j / e_star
                    ech.append(f0 - self._f(e, s, p, e_j + kappa * h))
                    lk.append(np.log(kappa))
            efc_al.append(self._f(e, s, p, np.array([e_star]))[0] - self._f(e, s, p, e_star + h))
            rho = np.nan
            if recaler and np.isfinite(e_j):
                debut = max(e_j - fenetre, float(e[0]))
                if e_j - debut >= 10.0:
                    f = self._f(e, s, p, np.array([debut, e_j]))
                    r_jum = (f[0] - f[1]) / (e_j - debut)
                    if r_jum > 1e-4:
                        rho = float(np.clip(max(r_cell, PENTE_MIN) / r_jum, 1 / 3, 3.0))
                        l_rho.append(np.log(rho))
                        f0 = self._f(e, s, p, np.array([e_j]))[0]
                        ch_vit.append(f0 - self._f(e, s, p, e_j + rho * h))
            if g is not None:
                e_k, s_k, p_avant, p_apres = g
                g_ecart.append(s_star - s_k)
                g_pente.append(p_apres)
                g_rapport.append(min(p_apres / max(p_avant, 1e-4), 100.0))
                if np.isfinite(e_j):
                    g_reste.append(e_k - e_j)
                    if np.isfinite(rho):
                        g_reste_vit.append((e_k - e_j) / rho)
        out["genou_part"] = np.full(m, len(g_ecart) / len(jumelles))
        if g_ecart:
            out["genou_ecart"] = np.full(m, float(np.median(g_ecart)))
            out["genou_pente"] = np.full(m, float(np.median(g_pente)))
            out["genou_rapport"] = np.full(m, float(np.median(g_rapport)))
        if g_reste:
            reste = float(np.median(g_reste))
            out["genou_reste"] = np.full(m, reste)
            out["genou_apres"] = h - reste
        if l_rho:
            out["log_rho"] = np.full(m, float(np.median(l_rho)))
            out["chute_vitesse"] = np.median(ch_vit, axis=0)
        if g_reste_vit:
            out["genou_apres_vitesse"] = h - float(np.median(g_reste_vit))
        if soh_al:
            out["chute_soh"] = np.median(soh_al, axis=0)
            out["couverture"] = np.mean(couv, axis=0)
        if ech:
            out["chute_echelle"] = np.median(ech, axis=0)
            out["log_kappa"] = np.full(m, float(np.median(lk)))
        if efc_al:
            out["chute_efc"] = np.median(efc_al, axis=0)
        return out

    def colonnes(self, cle, s_star, e_star, e_t, exclure=None, vitesse=None):
        """Variables des jumelles pour une origine ; vitesse = vitesse_cellule(V)."""
        e_t = np.atleast_1d(np.asarray(e_t, float))
        m = e_t.size
        J = {c: np.full(m, np.nan) for c in JUM_BRUTES}
        h = np.maximum(e_t - e_star, H_MIN)
        jumelles = [j for j in self.par_cle.get(cle, ()) if j[0] != exclure]
        J["jum_n"] = np.full(m, float(len(jumelles)))
        if jumelles:
            for nom, val in self._agreger(jumelles, s_star, e_star, h, vitesse).items():
                J["jum_" + nom] = val
        return J


# ----------------------------------------------------------------------------
# 5. Cible d'apprentissage et conversion en SoH
# ----------------------------------------------------------------------------
def masquer_jumeaux(X):
    """Copie de X sans les variables des jumelles (modèle « seul »)."""
    X = np.array(X, dtype=np.float32, copy=True)
    X[:, COL_JUMEAUX] = np.nan
    return X


def soh_depuis_sortie(sortie, s_star, chute_ref, cible):
    """Convertit la sortie du modèle en SoH, selon la cible apprise."""
    if cible == "ratio":
        return s_star - chute_ref * sortie
    if cible == "log":
        return s_star - chute_ref * np.exp(sortie)
    if cible == "residu":
        return s_star - chute_ref + sortie
    raise ValueError(cible)


def cible_depuis_soh(s_t, s_star, chute_ref, cible):
    """Cible d'apprentissage à partir du SoH vrai."""
    if cible == "ratio":
        return (s_star - s_t) / chute_ref
    if cible == "log":
        return np.log(np.maximum(s_star - s_t, 0.01 * chute_ref) / chute_ref)
    if cible == "residu":
        return s_t - (s_star - chute_ref)
    raise ValueError(cible)


def poids_cible(chute_ref, cible):
    """Poids qui rend la perte d'apprentissage égale à l'erreur en points de SoH."""
    return chute_ref if cible == "ratio" else np.ones_like(chute_ref)


def isotone_decroissante(y):
    """Suite non croissante la plus proche de y (moindres carrés) : algorithme PAV.

    On parcourt y ; dès que deux blocs voisins montent, on les fusionne et on leur
    donne leur moyenne, jusqu'à ce que la suite des blocs ne monte plus."""
    valeurs, tailles = [], []
    for v in y:
        valeurs.append(float(v))
        tailles.append(1)
        while len(valeurs) > 1 and valeurs[-2] < valeurs[-1]:
            v2, n2 = valeurs.pop(), tailles.pop()
            valeurs[-1] = (valeurs[-1] * tailles[-1] + v2 * n2) / (tailles[-1] + n2)
            tailles[-1] += n2
    return np.repeat(valeurs, tailles)


def bornes(soh, s_star, e_t, plancher=30.0, monotone=True):
    """Bornes physiques : entre le plancher et s*, et non croissant avec l'EFC.

    monotone : False (aucune contrainte), True ou "cummin" (minimum cumulé),
    "isotone" (projection sur les suites non croissantes, voir isotone_decroissante)."""
    soh = np.clip(soh, plancher, s_star + 0.5)
    if monotone and soh.size > 1:
        ordre = np.argsort(e_t, kind="stable")
        if monotone == "isotone":
            soh[ordre] = isotone_decroissante(soh[ordre])
        else:
            soh[ordre] = np.minimum.accumulate(soh[ordre])
    return soh

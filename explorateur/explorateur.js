/* Explorateur de prévisions : lit window.DONNEES (écrit par explorateur/preparer.py).
   Une cellule, une origine : ce que le modèle savait, ce qu'il a prédit, pourquoi,
   avec quelle fiabilité, et ce qui s'est réellement passé. */
(function () {
  "use strict";

  var racine = document.documentElement;
  var NS = "http://www.w3.org/2000/svg";
  function $(s) { return document.querySelector(s); }

  /* ---------- mode nuit / papier (même mémoire que le relevé) ---------- */
  var boutonsMode = document.querySelectorAll(".mode button");
  function appliquerMode(m) {
    racine.dataset.mode = m;
    boutonsMode.forEach(function (b) { b.setAttribute("aria-pressed", String(b.dataset.mode === m)); });
  }
  boutonsMode.forEach(function (b) {
    b.addEventListener("click", function () {
      try { localStorage.setItem("mode", b.dataset.mode); } catch (e) { /* mode privé */ }
      appliquerMode(b.dataset.mode);
    });
  });
  appliquerMode(racine.dataset.mode || "dark");

  var D = window.DONNEES;
  if (!D) {
    $(".app").innerHTML = '<p class="erreur-donnees">Fichier donnees.js absent&nbsp;: lancer explorateur/preparer.py.</p>';
    return;
  }

  /* ---------- outils ---------- */
  var NNB = " ";
  function fr(x, nd) {
    if (nd === undefined) nd = 2;
    if (x === null || x === undefined || !isFinite(x)) return "—";
    var s = Math.abs(x).toFixed(nd);
    var neg = x < 0 && Number(s) !== 0;
    var p = s.split(".");
    p[0] = p[0].replace(/\B(?=(\d{3})+(?!\d))/g, NNB);
    return (neg ? "−" : "") + p.join(",");
  }
  function frs(x, nd) {
    var s = fr(x, nd);
    return (isFinite(x) && x > 0 && Number(Math.abs(x).toFixed(nd === undefined ? 2 : nd)) !== 0) ? "+" + s : s;
  }
  function el(tag, attrs, parent) {
    var e = document.createElementNS(NS, tag);
    for (var k in attrs) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  }
  function chemin(pts) {
    var s = "";
    for (var i = 0; i < pts.length; i++) s += (i ? "L" : "M") + pts[i][0].toFixed(1) + "," + pts[i][1].toFixed(1);
    return s;
  }
  function pasJoli(etendue, n) {
    var brut = etendue / n, p = Math.pow(10, Math.floor(Math.log10(brut))), r = brut / p;
    return (r < 1.5 ? 1 : r < 3.5 ? 2 : r < 7.5 ? 5 : 10) * p;
  }
  function mediane(a) {
    if (!a.length) return NaN;
    var b = a.slice().sort(function (x, y) { return x - y; }), m = b.length >> 1;
    return b.length % 2 ? b[m] : (b[m - 1] + b[m]) / 2;
  }
  function pluriel(n, mot) { return n + " " + mot + (n > 1 ? "s" : ""); }
  /* espaces insécables avant « % » et « °C » (pas de symbole seul en début de ligne) */
  function insec(t) { return String(t).replace(/ (%|°C)/g, " $1"); }

  var C = {};
  D.meta.colonnes_origine.forEach(function (c, i) { C[c] = i; });
  var GROUPES = D.meta.groupes;

  /* ---------- état ---------- */
  var S = { ic: 0, io: 0, h: 200, verite: true, bande: true, ref: true, jum: true, seuil: 80,
            filtre: "tout", lecture: null, geo: null, dom: null };

  var ordre = D.cellules.map(function (c, i) { return i; }).sort(function (a, b) {
    var A = D.cellules[a], B = D.cellules[b];
    return (GROUPES.indexOf(A.groupe) - GROUPES.indexOf(B.groupe)) || (A.mae - B.mae);
  });

  /* ---------- en-tête de page ---------- */
  var M = D.meta;
  $("#chips").innerHTML =
    "<li><b>" + M.n_cellules + "</b> cellules jamais vues par le modèle</li>" +
    "<li>MAE de bout en bout <b>" + fr(M.mae_macro, 3) + "</b></li>" +
    "<li>référence physique seule <b>" + fr(M.mae_ref, 2) + "</b></li>" +
    "<li>bande à 80&nbsp;%&nbsp;: <b>" + fr(100 * M.couverture, 0) + "&nbsp;%</b> de couverture</li>";
  $("#n-cellules").textContent = M.n_cellules + " · jamais vues";
  $("#methode-1").innerHTML = "Les " + M.n_cellules + " cellules (" + M.n_dom.A + " du domaine A, " + M.n_dom.B +
    " du B, " + M.n_dom.C + " du C) ont été mises de côté avant l'entraînement&nbsp;: le modèle montré ici (LightGBM + réseau, " +
    "même code que la soumission) a été réentraîné sans elles, sur les 105 autres cellules du train. Sur ces cellules, " +
    "l'évaluateur officiel donne une MAE de 2,263&nbsp;; ce calcul la retrouve (" + fr(M.mae_macro, 3) + ").";
  $("#methode-3").innerHTML = "<strong>Bande de fiabilité.</strong> Quantiles 10&nbsp;% et 90&nbsp;% de l'erreur du même type " +
    "de modèle en validation croisée par cellule, mesurés sur les 105 autres cellules (jamais sur celles-ci), selon le groupe " +
    "(A avec jumelles, A sans jumelle, B et C), le nombre de check-ups connus et l'horizon. Une case de moins de " +
    M.min_cellules + " cellules reprend la valeur tous groupes confondus. Sur les " + M.n_cellules + " cellules, la valeur " +
    "réelle tombe dans la bande " + fr(100 * M.couverture, 0) + "&nbsp;% du temps en moyenne, pour 80&nbsp;% visés&nbsp;: " +
    "c'est une mesure honnête de l'erreur à attendre, pas un intervalle garanti. Les cellules dont la condition n'a jamais " +
    "été vue, ou qui traversent leur genou, sortent plus souvent de la bande.";

  /* ---------- liste des cellules ---------- */
  var maxMae = Math.max.apply(null, D.cellules.map(function (c) { return c.mae; }));
  function dessinerListe() {
    var ol = $("#liste"), html = "", groupe = null;
    ordre.forEach(function (i) {
      var c = D.cellules[i];
      if (S.filtre !== "tout" && c.groupe !== S.filtre) return;
      if (c.groupe !== groupe) { groupe = c.groupe; html += '<li class="groupe-t">' + groupe + "</li>"; }
      html += '<li><button type="button" data-i="' + i + '"' + (i === S.ic ? ' aria-current="true"' : "") + ">" +
        '<span class="lc-id"><span class="dom ' + c.dom.toLowerCase() + '">' + c.dom + "</span>·" + c.court + "</span>" +
        '<span class="lc-mae">' + fr(c.mae, 2) + " <small>pts</small></span>" +
        '<span class="lc-cond">' + (c.condition ? insec(c.condition) : "domaine " + c.dom + "&nbsp;: pas de condition reconnue") + "</span>" +
        '<span class="lc-barre" style="--v:' + (c.mae / maxMae).toFixed(3) + '"><i></i></span></button></li>';
    });
    ol.innerHTML = html;
  }
  $("#liste").addEventListener("click", function (ev) {
    var b = ev.target.closest("button[data-i]");
    if (b) choisirCellule(Number(b.dataset.i));
  });
  document.querySelectorAll(".filtres button").forEach(function (b) {
    b.addEventListener("click", function () {
      S.filtre = b.dataset.filtre;
      document.querySelectorAll(".filtres button").forEach(function (x) { x.setAttribute("aria-pressed", String(x === b)); });
      dessinerListe();
    });
  });

  /* ---------- données de l'origine courante ---------- */
  function courant() {
    var c = D.cellules[S.ic], O = c.origines[S.io], o = O[C.o];
    var cib = O[C.cibles];
    return {
      c: c, O: O, o: o, eo: c.efc[o], cib: cib,
      et: cib.map(function (t) { return c.efc[t]; }),
      vrai: cib.map(function (t) { return c.soh[t]; }),
      pred: O[C.pred], ref: O[C.ref], lgb: O[C.lgb], mlp: O[C.mlp], w: O[C.w],
      voie: O[C.voie], k: O[C.cle], nj: O[C.jum_n], ncu: O[C.n_cu],
      sS: O[C.s_star], eS: O[C.e_star], r0: O[C.r0], dg: O[C.detecteur_genou]
    };
  }
  function groupeDe(c, voie) { return c.dom !== "A" ? "B et C" : voie === 1 ? "A sans jumelle" : "A avec jumelles"; }
  function idxClasse(v, bornes, droite) {
    var n = bornes.length - 1;
    for (var i = 0; i < n; i++) {
      var a = bornes[i] === null ? -Infinity : bornes[i], b = bornes[i + 1] === null ? Infinity : bornes[i + 1];
      if (droite ? (v > a && v <= b) : (v >= a && v < b)) return i;
    }
    return v <= (bornes[0] === null ? -Infinity : bornes[0]) ? 0 : n - 1;
  }
  /* interpolation en log de l'horizon entre les centres des classes (comme preparer.py) */
  var LXS = M.centres_h.map(Math.log);
  function interp(x, xs, ys) {
    if (x <= xs[0]) return ys[0];
    for (var i = 1; i < xs.length; i++) if (x <= xs[i]) return ys[i - 1] + (x - xs[i - 1]) / (xs[i] - xs[i - 1]) * (ys[i] - ys[i - 1]);
    return ys[ys.length - 1];
  }
  function bandeDe(g, ncu, h) {
    var ic = idxClasse(ncu, M.bornes_cu, true), ih = idxClasse(h, M.bornes_h, false);
    var ligne = D.fiabilite[g][ic], x = Math.log(Math.max(h, 1)), v = ligne[ih];
    function col(k) { return interp(x, LXS, ligne.map(function (c) { return c[k]; })); }
    return { q10: col(0), q50: col(1), q90: col(2), mae: col(3), n: v[4], repli: v[5], cu: M.noms_cu[ic], hc: M.noms_h[ih] };
  }
  function bandes(x) {
    var g = groupeDe(x.c, x.voie);
    return x.et.map(function (e) { return bandeDe(g, x.ncu, e - x.eo); });
  }

  /* jumelles : alignement sur le SoH de l'ancrage, comme la variable du modèle */
  function fJum(tw, x) {
    var e = tw.e, s = tw.s, n = e.length;
    if (x >= e[n - 1]) return s[n - 1] - tw.p * (x - e[n - 1]);
    if (x <= e[0]) return s[0];
    var lo = 0, hi = n - 1;
    while (hi - lo > 1) { var mi = (lo + hi) >> 1; if (e[mi] <= x) lo = mi; else hi = mi; }
    var t = (x - e[lo]) / (e[hi] - e[lo] || 1);
    return s[lo] + t * (s[hi] - s[lo]);
  }
  function aligner(tw, sS) {
    var e = tw.e, s = tw.s, n = e.length;
    if (sS >= s[0]) return e[0];
    if (sS < s[n - 1]) return tw.p > 0 ? e[n - 1] + (s[n - 1] - sS) / tw.p : null;
    for (var i = 0; i < n - 1; i++) {
      if (s[i] >= sS && sS >= s[i + 1]) {
        var d = s[i] - s[i + 1];
        return d > 0 ? e[i] + (s[i] - sS) / d * (e[i + 1] - e[i]) : e[i];
      }
    }
    return null;
  }
  function jumellesDe(x) {
    if (x.voie !== 0 || x.k < 0 || !D.jumelles[x.k]) return [];
    return D.jumelles[x.k].cellules.map(function (tw) {
      var ej = aligner(tw, x.sS);
      return ej === null ? null : { tw: tw, ej: ej };
    }).filter(Boolean);
  }

  /* première traversée du seuil (interpolation linéaire) */
  function traversee(xs, ys, seuil) {
    for (var i = 0; i < ys.length; i++) {
      if (ys[i] < seuil) {
        if (i === 0) return { x: xs[0], deja: true };
        var t = (ys[i - 1] - seuil) / (ys[i - 1] - ys[i]);
        return { x: xs[i - 1] + t * (xs[i] - xs[i - 1]), deja: false };
      }
    }
    return null;
  }

  /* ---------- choix de la cellule et de l'origine ---------- */
  function domaine(c) {
    /* axe calé sur le SoH réel et les prévisions, sans les 2 % les plus basses (tout début de vie) */
    var ymin = Math.min.apply(null, c.soh), ymax = Math.max.apply(null, c.soh), preds = [];
    c.cu.forEach(function (u) { ymax = Math.max(ymax, u[2]); ymin = Math.min(ymin, u[2]); });
    c.origines.forEach(function (O) { O[C.pred].forEach(function (v) { preds.push(v); }); });
    preds.sort(function (a, b) { return a - b; });
    if (preds.length) ymin = Math.min(ymin, preds[Math.floor(0.02 * preds.length)]);
    var x1 = c.efc[c.efc.length - 1];
    return { x0: 0, x1: x1 * 1.025, y0: Math.max(30, Math.floor((ymin - 2) / 5) * 5),
             y1: Math.min(105, Math.ceil((ymax + .8) / 5) * 5) };
  }
  function choisirCellule(i, io) {
    arreter();
    S.ic = i;
    var c = D.cellules[i];
    S.dom = domaine(c);
    S.io = io !== undefined ? Math.max(0, Math.min(io, c.origines.length - 1)) : Math.round(0.35 * (c.origines.length - 1));
    var r = $("#origine");
    r.max = c.origines.length - 1;
    r.value = S.io;
    dessinerListe();
    /* faire défiler la liste seule (scrollIntoView ferait aussi défiler la page) */
    var ol = $("#liste"), b = ol.querySelector('button[aria-current="true"]');
    if (b) {
      var li = b.parentNode, haut = li.offsetTop - ol.offsetTop;
      if (haut < ol.scrollTop || haut + li.offsetHeight > ol.scrollTop + ol.clientHeight)
        ol.scrollTop = Math.max(0, haut - ol.clientHeight / 3);
    }
    tout();
  }
  function choisirOrigine(io) {
    var c = D.cellules[S.ic];
    S.io = Math.max(0, Math.min(io, c.origines.length - 1));
    $("#origine").value = S.io;
    tout();
  }
  function tout() {
    var x = courant();
    dessinerEntete(x);
    dessinerGraphe(x);
    dessinerOrigines(x);
    dessinerPanneaux(x);
    memoriser();
  }

  /* ---------- en-tête de la cellule ---------- */
  function dessinerEntete(x) {
    var c = x.c, n = c.origines.length;
    $("#entete").innerHTML =
      "<h2>Cellule<span>·" + c.court + "</span></h2>" +
      '<div class="etiquettes">' +
      '<span class="etiquette"><span class="dom ' + c.dom.toLowerCase() + '">domaine ' + c.dom + "</span></span>" +
      '<span class="etiquette">' + c.groupe + "</span>" +
      '<span class="etiquette ac">MAE <b>' + fr(c.mae, 2) + "</b></span>" +
      '<span class="etiquette">référence seule <b>' + fr(c.mae_ref, 2) + "</b></span>" +
      '<span class="etiquette">' + fr(c.efc[c.efc.length - 1], 0) + "&nbsp;EFC · " + pluriel(c.cu.length, "check-up") + "</span>" +
      "</div>" +
      '<div class="cond">' + (c.condition ? "Condition d'essai reconnue à la dernière origine&nbsp;: " + insec(c.condition)
        : "Domaine " + c.dom + "&nbsp;: pas de condition d'essai reconnue, donc pas de jumelles.") + "</div>";
    $("#origine-txt").innerHTML = "origine <b>" + (S.io + 1) + "</b>/" + n + " · EFC " + fr(x.eo, 0) +
      " · " + pluriel(x.ncu, "check-up") + " connu" + (x.ncu > 1 ? "s" : "") + " · SoH mesuré " + fr(x.sS, 1) + "&nbsp;%";
  }

  /* ---------- graphique principal ---------- */
  var MARGE = { l: 44, r: 16, t: 26, b: 36 };
  function echelles(W, H) {
    var d = S.dom, m = MARGE;
    return {
      W: W, H: H,
      X: function (v) { return m.l + (v - d.x0) / (d.x1 - d.x0) * (W - m.l - m.r); },
      Xinv: function (px) { return d.x0 + (px - m.l) / (W - m.l - m.r) * (d.x1 - d.x0); },
      Y: function (v) { return m.t + (d.y1 - v) / (d.y1 - d.y0) * (H - m.t - m.b); }
    };
  }
  function indexEpingle(x) {
    var cible = x.eo + S.h, best = 0, bd = Infinity;
    x.et.forEach(function (e, j) { var d = Math.abs(e - cible); if (d < bd) { bd = d; best = j; } });
    return best;
  }

  function dessinerGraphe(x) {
    var svg = $("#svg");
    svg.innerHTML = "";
    var W = Math.max(320, Math.round(svg.parentNode.clientWidth - 20));
    var H = Math.round(Math.max(300, Math.min(480, W * 0.47)));
    svg.setAttribute("viewBox", "0 0 " + W + " " + H);
    svg.setAttribute("width", W);
    svg.setAttribute("height", H);
    var g = echelles(W, H), X = g.X, Y = g.Y, d = S.dom, m = MARGE;
    S.geo = g;
    var c = x.c;

    var defs = el("defs", {}, svg);
    var cp = el("clipPath", { id: "zone" }, defs);
    el("rect", { x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b }, cp);

    /* grille et axes */
    var grille = el("g", { "class": "g-grille" }, svg), axe = el("g", { "class": "g-axe" }, svg);
    var py = pasJoli(d.y1 - d.y0, 6), px = pasJoli(d.x1 - d.x0, Math.max(3, Math.min(8, Math.round(W / 95))));
    for (var v = Math.ceil(d.y0 / py) * py; v <= d.y1 + 1e-9; v += py) {
      el("line", { x1: m.l, x2: W - m.r, y1: Y(v), y2: Y(v) }, grille);
      el("text", { x: m.l - 7, y: Y(v) + 3.5, "text-anchor": "end" }, axe).textContent = fr(v, 0);
    }
    for (var u = 0; u <= d.x1 + 1e-9; u += px) {
      el("line", { x1: X(u), x2: X(u), y1: m.t, y2: H - m.b, "stroke-opacity": .6 }, grille);
      el("text", { x: X(u), y: H - m.b + 15, "text-anchor": "middle" }, axe).textContent = fr(u, 0);
    }
    el("text", { "class": "titre", x: W - m.r, y: H - 4, "text-anchor": "end" }, axe).textContent = "EFC →";
    el("text", { "class": "titre", x: m.l - 7, y: 12, "text-anchor": "end" }, axe).textContent = "SoH %";

    var plot = el("g", { "clip-path": "url(#zone)" }, svg);
    var etiq = el("g", { "class": "g-etiquettes" }, svg);   /* étiquettes : remises au premier plan à la fin */
    var bs = bandes(x);

    /* jumelles alignées */
    var jums = S.jum ? jumellesDe(x) : [];
    jums.forEach(function (j) {
      var dx = x.eS - j.ej, tw = j.tw, avant = [], apres = [];
      for (var i = 0; i < tw.e.length; i++) {
        var pt = [X(tw.e[i] + dx), Y(tw.s[i])];
        if (tw.e[i] <= j.ej) avant.push(pt); else apres.push(pt);
      }
      if (avant.length) { avant.push(apres[0] || avant[avant.length - 1]); el("path", { "class": "g-jum", d: chemin(avant) }, plot); }
      if (apres.length > 1) el("path", { "class": "g-jum apres", d: chemin([[X(x.eS), Y(x.sS)]].concat(apres)) }, plot);
    });

    /* bande de fiabilité */
    if (S.bande && x.et.length) {
      var haut = x.et.map(function (e, j) { return [X(e), Y(x.pred[j] - bs[j].q10)]; });
      var bas = x.et.map(function (e, j) { return [X(e), Y(x.pred[j] - bs[j].q90)]; }).reverse();
      if (x.et.length > 1) el("path", { "class": "g-bande", d: chemin(haut.concat(bas)) + "Z" }, plot);
      else el("rect", { "class": "g-bande", x: haut[0][0] - 5, y: haut[0][1], width: 10, height: Math.max(1, bas[0][1] - haut[0][1]) }, plot);
    }

    /* SoH réel : passé (jamais donné au modèle) et futur */
    var passe = [], futur = [];
    for (var r = 0; r < c.efc.length; r++) {
      if (r <= x.o) passe.push([X(c.efc[r]), Y(c.soh[r])]);
      if (r >= x.o) futur.push([X(c.efc[r]), Y(c.soh[r])]);
    }
    el("path", { "class": "g-passe", d: chemin(passe) }, plot);
    if (S.verite) el("path", { "class": "g-futur", d: chemin(futur) }, plot);

    /* référence physique */
    if (S.ref) {
      var pr = [[X(x.eS), Y(x.sS)]].concat(x.et.map(function (e, j) { return [X(e), Y(x.ref[j])]; }));
      el("path", { "class": "g-ref", d: chemin(pr) }, plot);
    }

    /* seuil de fin de vie */
    var sv = S.seuil;
    if (sv > d.y0 && sv < d.y1) {
      el("line", { "class": "g-seuil", x1: m.l, x2: W - m.r, y1: Y(sv), y2: Y(sv) }, svg);
      el("text", { "class": "g-etiq rose fond", x: W - m.r - 4, y: Y(sv) - 5, "text-anchor": "end" }, etiq)
        .textContent = "fin de vie " + fr(sv, 0) + " %";
    }

    /* prévision */
    if (x.et.length) {
      el("line", { "class": "g-lien", x1: X(x.eS), y1: Y(x.sS), x2: X(x.et[0]), y2: Y(x.pred[0]) }, plot);
      el("path", { "class": "g-pred", d: chemin(x.et.map(function (e, j) { return [X(e), Y(x.pred[j])]; })) }, plot);
    }

    /* traversées du seuil */
    var fin = finDeVie(x);
    if (fin.pred && !fin.pred.deja) {
      el("line", { "class": "g-fin pred", x1: X(fin.pred.x), x2: X(fin.pred.x), y1: Y(sv), y2: H - m.b }, svg);
      el("text", { "class": "g-etiq mod fond", x: X(fin.pred.x) + 4, y: H - m.b - 6 }, etiq).textContent = "prévu";
    }
    if (S.verite && fin.vrai && fin.vrai.x > x.eo) {
      el("line", { "class": "g-fin vrai", x1: X(fin.vrai.x), x2: X(fin.vrai.x), y1: Y(sv), y2: H - m.b }, svg);
      el("text", { "class": "g-etiq fond", x: X(fin.vrai.x) + 4, y: H - m.b - 18 }, etiq).textContent = "réel";
    }

    /* origine */
    el("line", { "class": "g-origine", x1: X(x.eo), x2: X(x.eo), y1: m.t, y2: H - m.b }, svg);
    /* étiquette « origine » : décalée si l'anneau d'ancrage est dessous, à gauche du trait près du bord droit */
    var ox = X(x.eo) + 5, oa = "start";
    if (Y(x.sS) < m.t + 24 && X(x.eS) > ox - 14 && X(x.eS) < ox + 56) ox = X(x.eS) + 12;
    if (ox + 52 > W - m.r) { ox = X(x.eo) - 5; oa = "end"; }
    el("text", { "class": "g-etiq ac fond", x: ox, y: m.t + 11, "text-anchor": oa }, etiq).textContent = "origine";

    /* check-ups : connus (pleins), à venir (creux, si la vérité est révélée) */
    c.cu.forEach(function (u) {
      if (u[0] <= x.o) el("circle", { "class": "g-cu", cx: X(u[1]), cy: Y(u[2]), r: 4.2 }, svg);
      else if (S.verite) el("circle", { "class": "g-cu avenir", cx: X(u[1]), cy: Y(u[2]), r: 3.6 }, svg);
    });
    el("circle", { "class": "g-ancre", cx: X(x.eS), cy: Y(x.sS), r: 8 }, svg);

    /* cible épinglée */
    if (x.et.length) {
      var j = indexEpingle(x);
      el("line", { "class": "g-epingle", x1: X(x.et[j]), x2: X(x.et[j]), y1: m.t, y2: H - m.b }, svg);
      if (S.ref) el("circle", { "class": "g-pt ref", cx: X(x.et[j]), cy: Y(x.ref[j]), r: 3.6 }, svg);
      if (S.verite) el("circle", { "class": "g-pt vrai", cx: X(x.et[j]), cy: Y(x.vrai[j]), r: 4.2 }, svg);
      el("circle", { "class": "g-pt pred", cx: X(x.et[j]), cy: Y(x.pred[j]), r: 5 }, svg);
    }

    svg.appendChild(etiq);

    /* survol */
    var curseur = el("line", { "class": "g-curseur", y1: m.t, y2: H - m.b, visibility: "hidden" }, svg);
    var capte = el("rect", { "class": "g-capte", x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b }, svg);
    var bulle = $("#bulle");
    function proche(ev) {
      if (!x.et.length) return -1;
      var bx = svg.getBoundingClientRect(), ech = W / bx.width;
      var e = g.Xinv((ev.clientX - bx.left) * ech), best = 0, bd = Infinity;
      x.et.forEach(function (v, k) { var dd = Math.abs(v - e); if (dd < bd) { bd = dd; best = k; } });
      return best;
    }
    capte.addEventListener("mousemove", function (ev) {
      var k = proche(ev);
      if (k < 0) return;
      var cx = X(x.et[k]);
      curseur.setAttribute("x1", cx); curseur.setAttribute("x2", cx); curseur.setAttribute("visibility", "visible");
      var b = bs[k];
      bulle.innerHTML =
        '<div class="t">EFC ' + fr(x.et[k], 0) + " · horizon " + frs(x.et[k] - x.eo, 0) + "</div>" +
        '<div class="l"><i class="pastille pred"></i><span>prévu</span><b>' + fr(x.pred[k], 2) + " %</b></div>" +
        (S.verite ? '<div class="l"><i class="pastille vrai"></i><span>réel</span><b>' + fr(x.vrai[k], 2) + " %</b></div>" : "") +
        (S.ref ? '<div class="l"><i class="pastille ref"></i><span>référence</span><b>' + fr(x.ref[k], 2) + " %</b></div>" : "") +
        (S.bande ? '<div class="l"><i class="pastille bande"></i><span>bande 80 %</span><b>' + fr(x.pred[k] - b.q90, 1) +
          " – " + fr(x.pred[k] - b.q10, 1) + "</b></div>" : "") +
        (S.verite ? '<div class="l"><span>écart prévu − réel</span><b>' + frs(x.pred[k] - x.vrai[k], 2) + "</b></div>" : "") +
        '<div class="aide">clic&nbsp;: détailler cette cible</div>';
      bulle.hidden = false;
      /* un élément SVG n'a pas d'offsetLeft : on passe par les rectangles à l'écran */
      var fig = svg.parentNode, rs = svg.getBoundingClientRect(), rf = fig.getBoundingClientRect();
      var sx = rs.width / W, x0 = rs.left - rf.left, y0 = rs.top - rf.top;
      var left = x0 + cx * sx + 14;
      if (left + bulle.offsetWidth > rf.width - 6) left = x0 + cx * sx - bulle.offsetWidth - 14;
      bulle.style.left = Math.max(4, left) + "px";
      bulle.style.top = (y0 + m.t * sx + 6) + "px";
    });
    capte.addEventListener("mouseleave", function () { curseur.setAttribute("visibility", "hidden"); bulle.hidden = true; });
    capte.addEventListener("click", function (ev) {
      var k = proche(ev);
      if (k < 0) return;
      S.h = x.et[k] - x.eo;
      bulle.hidden = true;
      dessinerGraphe(x);
      dessinerPanneaux(x);
      memoriser();
    });

    /* légende et description */
    var leg = '<span><i class="pastille pred"></i>prévision</span>';
    if (S.bande) leg += '<span><i class="pastille bande"></i>bande de fiabilité à 80&nbsp;%</span>';
    if (S.verite) leg += '<span><i class="pastille vrai"></i>SoH réel à venir</span>';
    leg += '<span><i class="pastille passe"></i>SoH réel passé (non transmis au modèle)</span>';
    leg += '<span><i class="pastille cu"></i>check-ups connus</span>';
    if (S.ref) leg += '<span><i class="pastille ref"></i>référence physique</span>';
    if (S.jum) {
      if (jums.length) leg += '<span><i class="pastille jum"></i>' + pluriel(jums.length, "jumelle") + " alignée" + (jums.length > 1 ? "s" : "") + " sur le SoH</span>";
      else if (x.voie === 1) leg += '<span class="info">aucune jumelle dans le train&nbsp;: modèles «&nbsp;seuls&nbsp;»</span>';
      else if (x.voie === 2) leg += '<span class="info">domaine ' + c.dom + "&nbsp;: pas de jumelles</span>";
    }
    $("#legende").innerHTML = leg;
    var jj = x.et.length ? indexEpingle(x) : 0;
    svg.setAttribute("aria-label", "Cellule " + c.court + ", origine à " + fr(x.eo, 0) + " EFC : SoH prévu " +
      (x.et.length ? fr(x.pred[jj], 1) + " % à " + fr(x.et[jj], 0) + " EFC" : "") +
      (S.verite && x.et.length ? ", réel " + fr(x.vrai[jj], 1) + " %" : "") + ".");
  }

  function finDeVie(x) {
    var c = x.c, sv = S.seuil;
    var pred = x.sS < sv ? { x: x.eS, deja: true } : traversee([x.eS].concat(x.et), [x.sS].concat(x.pred), sv);
    var vrai = traversee(c.efc, c.soh, sv);
    return { pred: pred, vrai: vrai };
  }

  /* ---------- bande des origines ---------- */
  function dessinerOrigines(x) {
    var svg = $("#svg-origines"), c = x.c;
    svg.innerHTML = "";
    var W = S.geo.W, H = 74, m = MARGE, top = 6, bas = H - 16;
    svg.setAttribute("viewBox", "0 0 " + W + " " + H);
    svg.setAttribute("width", W);
    svg.setAttribute("height", H);
    var X = S.geo.X;
    var maes = c.origines.map(function (O) { return O[C.mae]; }), refs = c.origines.map(function (O) { return O[C.mae_ref]; });
    /* échelle sur le 95e centile : quelques origines du tout début (un seul check-up) ne
       doivent pas écraser le reste ; les barres coupées portent un repère en haut */
    var tri = maes.slice().sort(function (a, b) { return a - b; });
    var ymax = Math.max(1, tri[Math.floor(0.95 * (tri.length - 1))], mediane(refs)) * 1.15;
    var coupees = 0;
    var Y = function (v) { return bas - Math.min(v, ymax) / ymax * (bas - top); };
    var ax = el("g", { "class": "o-axe" }, svg);
    el("line", { x1: m.l, x2: W - m.r, y1: bas, y2: bas, stroke: "var(--line2)" }, svg);
    el("text", { x: m.l - 7, y: bas + 3, "text-anchor": "end" }, ax).textContent = "0";
    el("text", { x: m.l - 7, y: top + 8, "text-anchor": "end" }, ax).textContent = fr(ymax, 0);
    el("text", { x: W - m.r, y: H - 2, "text-anchor": "end" }, ax).textContent = W < 640 ? "EFC →" : "MAE de l'origine (points) · EFC de l'origine →";
    var ecart = c.origines.length > 1 ? (X(c.efc[c.origines[1][C.o]]) - X(c.efc[c.origines[0][C.o]])) : 10;
    var lw = Math.max(1.5, Math.min(9, ecart * 0.7));
    c.origines.forEach(function (O, i) {
      var cx = X(c.efc[O[C.o]]);
      el("rect", { "class": "o-barre" + (i === S.io ? " actuelle" : ""), x: cx - lw / 2, y: Y(O[C.mae]), width: lw,
                   height: Math.max(.5, bas - Y(O[C.mae])) }, svg);
      if (O[C.mae] > ymax) { coupees++; el("rect", { "class": "o-coupe", x: cx - lw / 2, y: top + 3, width: lw, height: 1.5 }, svg); }
      if (O[C.mae_ref] > ymax) el("circle", { "class": "o-hors", cx: cx, cy: top, r: 1.4 }, svg);
      else el("line", { "class": "o-ref", x1: cx - lw / 2 - .5, x2: cx + lw / 2 + .5, y1: Y(O[C.mae_ref]), y2: Y(O[C.mae_ref]) }, svg);
    });
    if (coupees) el("text", { x: m.l, y: H - 2 }, ax).textContent = pluriel(coupees, "barre") + " coupée" + (coupees > 1 ? "s" : "") +
      " au-delà de " + fr(ymax, 0) + (W < 640 ? " pts" : " points (trait clair)");
    var xc = X(x.eo);
    el("line", { "class": "o-curseur", x1: xc, x2: xc, y1: top - 4, y2: bas }, svg);
    var capte = el("rect", { "class": "o-capte", x: m.l, y: 0, width: W - m.l - m.r, height: H }, svg);
    capte.addEventListener("click", function (ev) {
      var bx = svg.getBoundingClientRect(), e = S.geo.Xinv((ev.clientX - bx.left) * W / bx.width), best = 0, bd = Infinity;
      c.origines.forEach(function (O, i) { var dd = Math.abs(c.efc[O[C.o]] - e); if (dd < bd) { bd = dd; best = i; } });
      arreter();
      choisirOrigine(best);
    });
  }

  /* ---------- panneaux ---------- */
  function dessinerPanneaux(x) {
    var c = x.c;
    if (!x.et.length) return;
    var j = indexEpingle(x), w = x.w;
    var bs = bandeDe(groupeDe(c, x.voie), x.ncu, x.et[j] - x.eo);

    /* 1. cascade : de l'ancrage à la prévision */
    var chute = x.sS - x.ref[j], cl = (1 - w) * x.lgb[j], cm = w * x.mlp[j];
    var finition = x.pred[j] - (x.ref[j] + cl + cm);
    var etapes = [
      { nom: "Ancrage", aide: "dernier check-up, à " + fr(x.eS, 0) + " EFC", v: x.sS, abs: true },
      { nom: "Chute de référence", aide: "loi en racine&nbsp;: r<sub>0</sub>·φ·h", v: -chute },
      { nom: "Correction LightGBM", aide: "× " + fr(1 - w, 1) + " (part des arbres)", v: cl },
      { nom: "Correction du réseau", aide: "× " + fr(w, 1) + " (part du réseau)", v: cm },
      { nom: "Bornes et isotonie", aide: "SoH ≤ s* + 0,5, courbe non croissante", v: finition }
    ];
    var niveaux = [x.sS], niv = x.sS;
    etapes.slice(1).forEach(function (e) { niv += e.v; niveaux.push(niv); });
    var tous = niveaux.concat([x.pred[j]]).concat(S.verite ? [x.vrai[j]] : []);
    var lo = Math.min.apply(null, tous) - .3, hi = Math.max.apply(null, tous) + .3, et = hi - lo;
    var html = "<h3>À l'horizon choisi</h3><p class=\"p-sous\">" + fr(x.et[j], 0) + "&nbsp;EFC, soit " +
      frs(x.et[j] - x.eo, 0) + "&nbsp;EFC après l'origine</p><div class=\"cascade\">";
    var prec = x.sS;
    etapes.forEach(function (e, i) {
      var a, l, cls;
      if (e.abs) { a = (x.sS - lo) / et; l = 0; cls = ""; }
      else {
        var nouv = prec + e.v;
        a = (Math.min(prec, nouv) - lo) / et; l = Math.abs(e.v) / et; cls = e.v < 0 ? "moins" : "plus";
        prec = nouv;
      }
      html += '<div class="lg ' + cls + '"><span class="nom">' + e.nom + "<small>" + e.aide + "</small></span>" +
        '<span class="val">' + (e.abs ? fr(e.v, 2) : frs(e.v, 2)) + '</span><span class="trait"><i style="--a:' +
        a.toFixed(4) + ";--l:" + l.toFixed(4) + '"></i></span></div>';
    });
    html += '<div class="lg total"><span class="nom">SoH prévu</span><span class="val">' + fr(x.pred[j], 2) +
      ' %</span><span class="trait"><i style="--a:' + ((x.pred[j] - lo) / et).toFixed(4) + ';--l:0"></i></span></div>';
    if (S.verite) {
      html += '<div class="lg vrai"><span class="nom">SoH réel<small>écart prévu − réel&nbsp;: ' + frs(x.pred[j] - x.vrai[j], 2) +
        " point" + (Math.abs(x.pred[j] - x.vrai[j]) >= 2 ? "s" : "") + '</small></span><span class="val">' + fr(x.vrai[j], 2) +
        ' %</span><span class="trait"><i style="--a:' + ((x.vrai[j] - lo) / et).toFixed(4) + ';--l:0"></i></span></div>';
    }
    html += "</div><p class=\"petit\">Cliquer sur le graphique pour choisir une autre cible.</p>";
    $("#p-decomp").innerHTML = html;

    /* 2. pourquoi cette prévision */
    var voie = x.voie === 0 ? "Modèle principal, avec " + pluriel(x.nj, "jumelle")
      : x.voie === 1 ? "Modèles «&nbsp;seuls&nbsp;»&nbsp;: condition absente du train"
      : "Domaine " + c.dom + "&nbsp;: modèle principal, sans jumelles";
    var nomO = x.k >= 0 && D.jumelles[x.k] ? D.jumelles[x.k].nom : "";
    var cond = nomO ? insec(nomO) : "non reconnue";
    if (c.condition && nomO !== c.condition)
      cond += "<small>avec l'historique connu à cette origine&nbsp;; à la dernière origine&nbsp;: " + insec(c.condition) + "</small>";
    var pente = x.ncu >= 3 ? fr(100 * x.r0, 2) + " points par 100&nbsp;EFC<small>sur les 4 derniers check-ups</small>"
      : fr(100 * x.r0, 2) + " points par 100&nbsp;EFC<small>pente médiane du train&nbsp;: moins de 3 check-ups</small>";
    var genou = x.dg === null ? "—<small>il faut au moins 7 check-ups pour le mesurer</small>"
      : fr(x.dg, 2) + "<small>" + (x.dg > 1.15 ? "pente récente / pente prévue par la loi en racine&nbsp;: la perte accélère, le genou peut approcher"
        : x.dg < 0.85 ? "pente récente / pente prévue par la loi en racine&nbsp;: la perte ralentit plus que prévu"
        : "pente récente / pente prévue par la loi en racine&nbsp;: la cellule suit la loi en racine") + "</small>";
    var h2 = '<h3>Pourquoi cette prévision</h3><p class="p-sous">' + voie + '</p><dl class="dv">' +
      "<dt>condition</dt><dd>" + cond + "</dd>" +
      "<dt>check-ups</dt><dd>" + pluriel(x.ncu, "connu") + "<small>dernier à " + fr(x.eS, 0) +
        "&nbsp;EFC, " + fr(x.eo - x.eS, 0) + "&nbsp;EFC avant l'origine</small></dd>" +
      "<dt>pente</dt><dd>" + pente + "</dd>" +
      "<dt>genou</dt><dd>" + genou + "</dd>";
    var jums = jumellesDe(x);
    if (jums.length) {
      var hh = Math.max(x.et[j] - x.eS, 1);
      var chutes = jums.map(function (q) { return fJum(q.tw, q.ej) - fJum(q.tw, q.ej + hh); });
      h2 += "<dt>jumelles</dt><dd>perdent " + fr(mediane(chutes), 2) + " points en médiane sur cet horizon" +
        "<small>la référence prévoit " + fr(chute, 2) + "&nbsp;; chaque jumelle repart du moment où elle avait le même SoH</small></dd>";
    }
    h2 += "<dt>mélange</dt><dd>LightGBM " + fr(100 * (1 - w), 0) + "&nbsp;% · réseau " + fr(100 * w, 0) + "&nbsp;%</dd></dl>";
    $("#p-pourquoi").innerHTML = h2;

    /* 3. fiabilité et fin de vie */
    var bas = x.pred[j] - bs.q90, haut = x.pred[j] - bs.q10;
    var lo2 = Math.min(bas, x.pred[j], S.verite ? x.vrai[j] : Infinity) - .6;
    var hi2 = Math.max(haut, x.pred[j], S.verite ? x.vrai[j] : -Infinity) + .6;
    var P = function (v) { return ((v - lo2) / (hi2 - lo2) * 100).toFixed(2) + "%"; };
    var dedans = x.vrai[j] >= bas && x.vrai[j] <= haut;
    var repli = bs.repli === 1 ? " (trop peu de cas dans ce groupe&nbsp;: tous groupes confondus)"
      : bs.repli === 2 ? " (trop peu de cas&nbsp;: horizon seul)" : "";
    var h3 = '<h3>Fiabilité et fin de vie</h3><p class="p-sous">SoH attendu entre ' + fr(bas, 1) + " et " + fr(haut, 1) + "&nbsp;%" +
      (S.verite ? '<span class="verdict ' + (dedans ? "oui" : "non") + '">' + (dedans ? "réel dans la bande" : "réel hors bande") + "</span>" : "") +
      '</p><div class="intervalle"><div class="axe"></div><div class="zone" style="left:' + P(bas) + ";width:calc(" + P(haut) +
      " - " + P(bas) + ')"></div><div class="pred" style="left:' + P(x.pred[j]) + '" title="prévu"></div>' +
      (S.verite ? '<div class="vrai" style="left:' + P(x.vrai[j]) + '" title="réel"></div>' : "") +
      '</div><div class="intervalle-leg"><span><i class="pastille bande"></i>bande</span><span><i class="trait-p"></i>prévu</span>' +
      (S.verite ? '<span><i class="trait-v"></i>réel</span>' : "") + "</div>" +
      '<p class="petit">En validation croisée, 8 fois sur 10, l\'erreur sur des cas semblables (' + groupeDe(c, x.voie) + ", " +
      bs.cu + " check-up" + (bs.cu === "1" ? "" : "s") + ", horizon " + bs.hc + "&nbsp;EFC) restait dans cette bande" + repli +
      "&nbsp;; erreur moyenne " + fr(bs.mae, 2) + " points, " + bs.n + " cellules.</p>";
    var fin = finDeVie(x), sv = fr(S.seuil, 0) + "&nbsp;%";
    var tp = !fin.pred ? "pas avant " + fr(x.et[x.et.length - 1], 0) + "&nbsp;EFC<small>fin des données de la cellule</small>"
      : fin.pred.deja ? "déjà atteinte<small>le dernier check-up est sous le seuil</small>"
      : fin.pred.x <= x.eo ? fr(fin.pred.x, 0) + "&nbsp;EFC<small>avant l'origine&nbsp;: la prévision part du dernier check-up, à " +
          fr(x.eS, 0) + "&nbsp;EFC</small>"
      : fr(fin.pred.x, 0) + "&nbsp;EFC<small>dans " + fr(fin.pred.x - x.eo, 0) + "&nbsp;EFC</small>";
    h3 += '<dl class="dv"><dt>sous ' + sv + "</dt><dd>prévu&nbsp;: " + tp + "</dd>";
    if (S.verite) {
      var tv = !fin.vrai ? "jamais dans les données"
        : fr(fin.vrai.x, 0) + "&nbsp;EFC" + (fin.vrai.x <= x.eo ? "<small>déjà franchi avant l'origine</small>" : "");
      if (fin.pred && fin.vrai && !fin.pred.deja && fin.vrai.x > x.eo) tv += "<small>écart prévu − réel&nbsp;: " + frs(fin.pred.x - fin.vrai.x, 0) + "&nbsp;EFC</small>";
      h3 += "<dt>réel</dt><dd>" + tv + "</dd>";
    }
    h3 += "<dt>origine</dt><dd>MAE " + fr(x.O[C.mae], 2) + " points sur " + pluriel(x.O[C.n_cibles], "cible") +
      "<small>référence physique seule&nbsp;: " + fr(x.O[C.mae_ref], 2) + "</small></dd></dl>";
    $("#p-fiab").innerHTML = h3;

    /* tableau des valeurs */
    var bsAll = bandes(x);
    var t = "<thead><tr><th class=\"n\">EFC cible</th><th class=\"n\">horizon</th><th class=\"n\">prévu</th><th class=\"n\">réel</th>" +
      "<th class=\"n\">écart</th><th class=\"n\">référence</th><th class=\"n\">bande 80 %</th></tr></thead><tbody>";
    x.et.forEach(function (e, k) {
      t += "<tr" + (k === j ? ' class="epingle"' : "") + '><td class="n">' + fr(e, 0) + '</td><td class="n">' + frs(e - x.eo, 0) +
        '</td><td class="n">' + fr(x.pred[k], 2) + '</td><td class="n">' + (S.verite ? fr(x.vrai[k], 2) : "·") +
        '</td><td class="n">' + (S.verite ? frs(x.pred[k] - x.vrai[k], 2) : "·") + '</td><td class="n">' + fr(x.ref[k], 2) +
        '</td><td class="n">' + fr(x.pred[k] - bsAll[k].q90, 1) + " – " + fr(x.pred[k] - bsAll[k].q10, 1) + "</td></tr>";
    });
    $("#table").innerHTML = t + "</tbody>";
  }

  /* ---------- lecture automatique ---------- */
  var btnLecture = $("#lecture");
  function arreter() {
    if (S.lecture) { clearInterval(S.lecture); S.lecture = null; }
    btnLecture.setAttribute("aria-pressed", "false");
    btnLecture.textContent = "▶ rejouer la vie";
  }
  btnLecture.addEventListener("click", function () {
    if (S.lecture) { arreter(); return; }
    var c = D.cellules[S.ic], n = c.origines.length;
    if (S.io >= n - 1) S.io = 0;
    var pas = Math.max(1, Math.round(n / 160));
    btnLecture.setAttribute("aria-pressed", "true");
    btnLecture.textContent = "❚❚ pause";
    S.lecture = setInterval(function () {
      if (S.io >= n - 1) { arreter(); return; }
      choisirOrigine(Math.min(n - 1, S.io + pas));
    }, 70);
  });

  /* ---------- commandes ---------- */
  $("#origine").addEventListener("input", function (e) { arreter(); choisirOrigine(Number(e.target.value)); });
  $("#prec").addEventListener("click", function () { arreter(); choisirOrigine(S.io - 1); });
  $("#suiv").addEventListener("click", function () { arreter(); choisirOrigine(S.io + 1); });
  [["#opt-verite", "verite"], ["#opt-bande", "bande"], ["#opt-ref", "ref"], ["#opt-jum", "jum"]].forEach(function (p) {
    $(p[0]).addEventListener("change", function (e) { S[p[1]] = e.target.checked; tout(); });
  });
  $("#seuil").addEventListener("input", function (e) {
    var v = Number(e.target.value);
    if (isFinite(v) && v >= 30 && v <= 100) { S.seuil = v; tout(); }
  });
  document.addEventListener("keydown", function (e) {
    var t = e.target.tagName;
    if (t === "INPUT" || t === "TEXTAREA" || t === "SELECT" || e.metaKey || e.ctrlKey || e.altKey) return;
    var n = D.cellules[S.ic].origines.length;
    if (e.key === "ArrowRight") { arreter(); choisirOrigine(S.io + 1); e.preventDefault(); }
    else if (e.key === "ArrowLeft") { arreter(); choisirOrigine(S.io - 1); e.preventDefault(); }
    else if (e.key === "Home") { arreter(); choisirOrigine(0); e.preventDefault(); }
    else if (e.key === "End") { arreter(); choisirOrigine(n - 1); e.preventDefault(); }
  });
  var attente = null;
  addEventListener("resize", function () {
    clearTimeout(attente);
    attente = setTimeout(function () { var x = courant(); dessinerGraphe(x); dessinerOrigines(x); }, 120);
  });

  /* ---------- adresse : #cellule=…&o=…&h=… (pour revenir sur une vue) ---------- */
  function memoriser() {
    var c = D.cellules[S.ic];
    var h = "#cellule=" + c.court + "&o=" + S.io + "&h=" + Math.round(S.h);
    if (location.hash !== h && history.replaceState) history.replaceState(null, "", h);
  }
  function lireAdresse() {
    var p = {};
    location.hash.slice(1).split("&").forEach(function (kv) { var a = kv.split("="); if (a[0]) p[a[0]] = decodeURIComponent(a[1] || ""); });
    var i = D.cellules.findIndex(function (c) { return c.court === p.cellule; });
    if (p.h && isFinite(Number(p.h))) S.h = Number(p.h);
    return i >= 0 ? { i: i, o: p.o !== undefined ? Number(p.o) : undefined } : null;
  }

  /* ---------- départ : une cellule A avec jumelles, longue, d'erreur médiane ---------- */
  var adr = lireAdresse();
  if (adr) choisirCellule(adr.i, adr.o);
  else {
    var cand = ordre.filter(function (i) { return D.cellules[i].groupe === "A avec jumelles" && D.cellules[i].origines.length >= 150; });
    if (!cand.length) cand = ordre.slice();
    var med = mediane(cand.map(function (i) { return D.cellules[i].mae; }));
    cand.sort(function (a, b) { return Math.abs(D.cellules[a].mae - med) - Math.abs(D.cellules[b].mae - med); });
    choisirCellule(cand[0]);
  }
})();

# Arbitrage dynamique sur l'arbre trinomial

Note de travail : *Recalibration des probabilités de prix sur un arbre trinomial et absence
d'arbitrage dynamique* (44 pages, en français).

## Résultat principal

Sur un arbre trinomial non recombinant (pas de +1, 0, −1 tick, horizon N), le marché cote à
chaque date une probabilité de prix P̃ₜ sur les chemins. Un *modèle de recalibration* décrit
les cotations futures possibles par un arbre fini d'états d'information (chemin, étiquettes
des cotations). Le théorème principal : il n'existe pas d'arbitrage dynamique si et seulement
s'il existe une probabilité Q sur les issues, qui charge chaque issue, telle que
P̃ₜ(A) = Q(S ∈ A | 𝒢ₜ) pour tout ensemble de chemins A et toute date t. La forme locale
(mélange à poids strictement positifs des cotations suivantes) se teste par programmation
linéaire.

Conséquences traitées dans la note : arbitrage pour une règle de recalibration déterministe
incompatible ; absence d'arbitrage robuste quand la règle est inconnue ; conditions sur les
densités risque-neutres ; condition de dérive de type Heath–Jarrow–Morton ; non-identifiabilité
de la règle à partir des cotations observées ; lien avec les travaux hors arbre.

## Contenu du dépôt

| Chemin | Contenu |
|---|---|
| `paper/main.tex`, `paper/sec*.tex`, `paper/app-*.tex` | sources LaTeX |
| `paper/refs.bib` | bibliographie (DOI vérifiés dans Crossref, enregistrements arXiv) |
| `paper/verification-numbers.tex` | macros `\Num...` générées par le script ; aucun nombre n'est tapé à la main |
| `paper/arbitrage-dynamique-arbre-trinomial.pdf` | version compilée |
| `code/verification.py` | vérifications : exemples en arithmétique exacte, tests de mélange et recherche directe d'arbitrage par programmation linéaire, tests sur modèles aléatoires, test statique sur les RND |
| `references/verification-references.csv` | contrôle des références (identifiant, verdict, titre, revue, volume, pages, avis éventuels) |
| `notebook/Dynamic_arbitrage.ipynb` | notebook d'origine de la question |

## Compiler

```sh
cd paper
xelatex main.tex && bibtex main && xelatex main.tex && xelatex main.tex
```

## Régénérer les nombres

```sh
python3 code/verification.py paper/verification-numbers.tex
```

Python 3, NumPy et SciPy (fonction `linprog`, solveur HiGHS). Graine 20261211 ; durée
d'environ 10 s.

# DYN_FHN_rapport_2026

Projet de **M2 Bioinformatique – UE BS1** : étude du modèle de **FitzHugh-Nagumo (FHN)** et des
**ondes de déclenchement spatiales** (_trigger waves_).

Auteurs : **Arthur Griot** et **David Ndjabengue Doumbeneny**

Ce dépôt contient l'ensemble des scripts Python nécessaires à la création des figures du rapport,
ainsi que les figures produites.

---
## 1. Environnement
Ce projet a été réalisé dans un environnement conda contenant :
- python 3.14.8
- numpy 2.5.3
- sympy 1.14.0
  
## 2. Contexte

Le projet s'appuie sur l'article :

> Gelens L., Anderson G. A., Ferrell J. E. Jr. (2014). _Spatial trigger waves: positive feedback gets you a long way_. **Molecular Biology of the Cell**, 25(22).

(fichier `Gelens-MBoC14 copie.pdf`)

Les _trigger waves_ sont des ondes qui se propagent sans s'atténuer dans un milieu biologique
(potentiel d'action, vagues calciques, ondes mitotiques, apoptose…). Elles naissent du couplage
entre une **réaction locale non linéaire** (boucle de rétroaction positive) et la **diffusion**.
L'objectif du projet est de reproduire les principales figures de l'article puis d'aller un peu
plus loin (effet séparé des paramètres, stabilité numérique, rôle de ε).

## 3. Le modèle de FitzHugh-Nagumo

### 3.1 Réaction locale (un point isolé)

$$
\frac{du}{dt} = u - u^3 - v
\qquad\qquad
\frac{dv}{dt} = \varepsilon\,(u - b\,v + a)
$$

| Symbole | Rôle                                                              |
| ------- | ----------------------------------------------------------------- |
| `u`     | variable rapide « activatrice » (ex. potentiel de membrane)       |
| `v`     | variable lente « inhibitrice » / de récupération                  |
| `a`     | décale la nullcline de `v` (seuil d'activation)                   |
| `b`     | pente de la nullcline de `v` : détermine le **régime** du système |
| `ε`     | rapport d'échelles de temps entre `v` et `u` (ε ≪ 1 → `v` lent)   |

**Nullclines** : `v = u − u³` (nullcline de `u`, cubique) et `v = (u + a) / b` (nullcline de `v`, droite).
Les points d'équilibre sont leurs intersections ; leur stabilité est déterminée par les valeurs
propres de la jacobienne :

$$
J = \begin{pmatrix} 1 - 3u^{*2} & -1 \\ \varepsilon & -\varepsilon b \end{pmatrix}
$$

Selon `b` (avec `a = 0.1`), on obtient trois régimes :

| Régime        | `b` | Comportement                                                                            |
| ------------- | --- | --------------------------------------------------------------------------------------- |
| **Bistable**  | 2   | deux états stables séparés par un seuil                                                 |
| **Excitable** | 1.5 | un seul état stable, mais une perturbation supra-seuil déclenche une excursion complète |
| **Oscillant** | 1   | point fixe instable → cycle limite (oscillations spontanées)                            |

### 3.2 Réaction + diffusion (tube 1D)

$$
\frac{\partial u}{\partial t} = u - u^3 - v + D\,\frac{\partial^2 u}{\partial x^2}
\qquad
\frac{\partial v}{\partial t} = \varepsilon\,(u - b\,v + a) + D\,\frac{\partial^2 v}{\partial x^2}
$$

Le Laplacien est discrétisé par différences finies (`u[i+1] − 2u[i] + u[i−1]`) avec des **bords
sans flux** (conditions de Neumann).

---

## 4. Organisation du dépôt

```
DYN_FHN_rapport_2026/
├── README.md
├── Gelens-MBoC14 copie.pdf          # Article de référence
├── Scripts/
│   ├── Fig_1_type_reactions.py      # Figure 1
│   ├── Fig_2_effet_variables.py     # Figure 2
│   ├── Fig_3_4_5.py                 # Figures 3, 4, 5A, 5B, 5C
│   └── Fig_epsilon.py               # Figure 6 (effet de ε)
└── Figures/
    ├── Fig_1_types_reactions.png
    ├── Fig_2_effet_variables.png
    ├── figure_3.png
    ├── figure_4.png
    ├── figure_5A.png
    └── Annexe/
        ├── Fig_Annexe_type_points.png
        ├── figure_5B_u0_seul.png
        ├── figure_5B_b_seul.png
        ├── figure_5B_combinee.png
        ├── figure_5C_pas_de_temps.png
        ├── figure_6_epsilon.png
        └── figure_6_epsilon_local.png
```

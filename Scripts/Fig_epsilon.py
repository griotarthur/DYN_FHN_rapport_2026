## Projet BS1 — Effet du paramètre epsilon (échelle de temps de v)
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

A = 0.1
B = 1          # régime oscillant
U0 = -0.33
V0 = -0.3
OUTPUT = Path("bs1_figures")
OUTPUT.mkdir(exist_ok=True)


def reaction(u, v, epsilon, a=A, b=B):
    """
    Calcule la partie "réaction" du modèle de FitzHugh-Nagumo, c'est-à-dire ce que fait
    chaque point s'il est isolé (sans diffusion).

    Parametres
    ----------
        u (float ou np.array) : La valeur de u.
        v (float ou np.array) : La valeur de v.
        epsilon (float ou np.array) : La vitesse de v par rapport à u (une valeur par point possible).
        a (float) : La valeur du parametre a.
        b (float) : La valeur du parametre b.

    Retour
    ------
        tuple (du, dv) contenant les dérivées de u et de v.
    """
    # epsilon peut être un scalaire ou un tableau (une valeur par position)
    return u - u**3 - v, epsilon * (u - b * v + a)


def simulate(u0, epsilon, dt=0.02, duration=400):
    """
    Simule un ou plusieurs points isolés (sans espace) avec la méthode de Runge-Kutta
    d'ordre 2 (point milieu). Si epsilon est un tableau, chaque valeur donne un
    oscillateur indépendant, et tous sont simulés en même temps.

    Parametres
    ----------
        u0 (float) : La valeur initiale de u (v part de V0).
        epsilon (float ou liste) : La ou les valeurs du parametre epsilon.
        dt (float) : Le pas de temps.
        duration (float) : La durée de la simulation.

    Retour
    ------
        tuple (time, u, v) : le vecteur de temps et les tableaux u[temps, oscillateur]
        et v[temps, oscillateur].
    """
    # RK2 (point milieu) ; epsilon peut être un tableau -> plusieurs oscillateurs indépendants d'un coup
    epsilon = np.asarray(epsilon, dtype=float)
    time = np.arange(0, duration + dt, dt)
    u = np.empty((len(time),) + epsilon.shape)
    v = np.empty_like(u)
    u[0], v[0] = u0, V0
    for i in range(1, len(time)):
        ui, vi = u[i - 1], v[i - 1]
        du1, dv1 = reaction(ui, vi, epsilon)
        du2, dv2 = reaction(ui + dt * du1 / 2, vi + dt * dv1 / 2, epsilon)
        u[i] = ui + dt * du2
        v[i] = vi + dt * dv2
    return time, u, v


def periode(time, u, t_debut):
    """
    Mesure la période moyenne d'une oscillation, comme l'écart moyen entre deux passages
    montants de u par 0, en ne gardant que la fin de la simulation (régime établi).

    Parametres
    ----------
        time (np.array) : Le vecteur de temps.
        u (np.array) : Les valeurs de u à chaque instant.
        t_debut (float) : L'instant à partir duquel la mesure commence.

    Retour
    ------
        float : La période moyenne, ou NaN s'il y a moins de trois passages par 0.
    """
    # période moyenne = écart moyen entre deux passages montants de u par 0 (régime établi)
    s = u[time >= t_debut]
    montees = np.where((s[:-1] < 0) & (s[1:] >= 0))[0]
    return np.diff(montees).mean() * (time[1] - time[0]) if len(montees) > 2 else np.nan


def laplacian(y):
    """
    Calcule le Laplacien discret de y le long du tube, avec des bords sans flux.

    Parametres
    ----------
        y (np.array) : Les valeurs d'une variable (u ou v) en chaque point du tube.

    Retour
    ------
        np.array de même taille que y contenant le Laplacien en chaque point.
    """
    y_extended = np.pad(y, 1, mode="edge")
    return y_extended[2:] - 2 * y + y_extended[:-2]


def simulate_tube(u0, v0, epsilon, D, duration, dt, save_every=1):
    """
    Simule le tube entier (réaction + diffusion) avec la méthode d'Euler explicite.

    Parametres
    ----------
        u0 (np.array) : La valeur initiale de u en chaque point du tube.
        v0 (np.array) : La valeur initiale de v en chaque point du tube.
        epsilon (float ou np.array) : Le parametre epsilon, identique partout ou propre à chaque point.
        D (float) : Le coefficient de diffusion.
        duration (float) : La durée de la simulation.
        dt (float) : Le pas de temps.
        save_every (float) : L'intervalle de temps entre deux états enregistrés.

    Retour
    ------
        np.array frames[temps, position] contenant u aux instants enregistrés.
    """
    u, v = u0.copy(), v0.copy()
    frames = [u]
    for step in range(1, round(duration / dt) + 1):
        du, dv = reaction(u, v, epsilon)
        u, v = u + dt * (du + D * laplacian(u)), v + dt * (dv + D * laplacian(v))
        if step % round(save_every / dt) == 0:
            frames.append(u)
    return np.array(frames)  # frames[temps, position]


def save(fig, name):
    """
    Enregistre une figure dans le dossier OUTPUT puis la ferme pour libérer la mémoire.

    Parametres
    ----------
        fig (matplotlib.figure.Figure) : La figure à enregistrer.
        name (str) : Le nom du fichier image.
    """
    fig.savefig(OUTPUT / name, dpi=150)
    plt.close(fig)


# ----- Figure 6 : influence de epsilon (une seule figure pour le rapport)
# (a) oscillateur isolé : période en fonction de epsilon
eps_balayage = np.geomspace(0.001, 0.4, 25)
time_b, u_b, _ = simulate(U0, eps_balayage, dt=0.02, duration=8000)
periodes = np.array([periode(time_b, u_b[:, k], 4000) for k in range(len(eps_balayage))])
# Pour b = 1 le point fixe vérifie u*³ = -a ; les oscillations cessent quand la trace
# du jacobien (1 - 3u*² - ε·b) devient négative (bifurcation de Hopf)
eps_hopf = (1 - 3 * np.cbrt(A) ** 2) / B

# (b, c) tube avec epsilon aléatoire en chaque point + région rapide au centre
position = np.arange(-500, 501)
N = len(position)
centre = N // 2
rng = np.random.default_rng(20)  # graine fixe
eps_fond = rng.uniform(0.0001, 0.03, N)
cas = {
    "(b) Un seul point rapide au centre (ε = 0,1)": 0,
    "(c) Bloc central de 41 points rapides (ε = 0,1)": 20,
}

fig = plt.figure(figsize=(13, 5.5), constrained_layout=True)
grille = fig.add_gridspec(2, 2, width_ratios=[1, 2.2])
ax = fig.add_subplot(grille[:, 0])
ok = ~np.isnan(periodes)
ax.loglog(eps_balayage[ok], periodes[ok], "o", label="simulation")
ax.loglog(eps_balayage, 2 / eps_balayage, "k--", lw=1, label="T = 2/ε")
ax.axvline(eps_hopf, color="r", ls=":", label=f"plus d'oscillation (ε ≈ {eps_hopf:.2f})")
ax.set(xlabel="ε", ylabel="Période T", title="(a) Un point seul : période selon ε")
ax.legend(fontsize=8)

for k, (titre, demi_largeur) in enumerate(cas.items()):
    epsilon = eps_fond.copy()
    epsilon[centre - demi_largeur: centre + demi_largeur + 1] = 0.1
    u = simulate_tube(np.full(N, U0), np.full(N, V0), epsilon, D=2, duration=3000, dt=0.01, save_every=5)
    t = np.arange(len(u)) * 5
    T_centre, T_bord = periode(t, u[:, centre], 2000), periode(t, u[:, centre + 400], 2000)
    axt = fig.add_subplot(grille[k, 1])
    image = axt.imshow(u.T, origin="lower", aspect="auto", cmap="jet",
                       extent=[0, 3000, -500, 500], vmin=-1.5, vmax=1.5)
    axt.set(ylabel="Position", title=f"{titre} — période : centre ≈ {T_centre:.0f}, bord ≈ {T_bord:.0f}")
    axt.title.set_fontsize(10)
    if k == 1:
        axt.set_xlabel("Temps")
    else:
        axt.set_xticklabels([])
    fig.colorbar(image, ax=axt, label="u", pad=0.01)
fig.suptitle("Figure 6 — Influence de ε : fréquence locale (a) et organisation des ondes dans le tube (b, c)")
save(fig, "figure_6_epsilon.png")

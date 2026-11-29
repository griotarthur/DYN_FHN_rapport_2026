# Arthur GRIOT et David Ndjabengue Doumbeneny 

# Reproduction des figures 3, 4 et 5 de Gelens et al. (2014), "Spatial trigger waves 
# Pour aller un peu plus loin on aussi étudié l'influence du pas de temps sur la stabilité de simulation. 

from pathlib import Path

import matplotlib.pyplot as plt 
import numpy as np 


# Paramètres et conditions initiales communs à toutes les figures
A = 0.1
EPSILON = 0.01 # Vitesse de v par rapport à u 
V0 = -0.3 # Valeur initiale de v, identique en tout point du tube.
THRESHOLD_fig4 = -0.33  # Seuil de la fig 4
OUTPUT = Path("bs1_figures") # Dossier où sont enregistrées les figures.
OUTPUT.mkdir(exist_ok=True) 

def reaction(u,v,b):
    """
    Calcule la partie "réaction" du modèle de FitzHugh-Nagumo, c'est-à-dire ce que fait
    chaque point du tube s'il est isolé (sans diffusion).

    Parametres
    ----------
        u (float ou np.array) : La valeur de u (en un point ou en chaque point du tube).
        v (float ou np.array) : La valeur de v.
        b (float ou np.array) : La valeur du parametre b (peut varier d'un point à l'autre).

    Retour
    ------
        tuple (du, dv) contenant les dérivées de u et de v.
    """
    return u - u**3 -v, EPSILON * (u - b*v + A)

def simulate(b,u0,dt=0.02,duration=400):
    """
    Simule un seul point (sans espace) avec la méthode de Runge-Kutta d'ordre 2
    , plus précise qu'Euler pour un même pas de temps.

    Parametres
    ----------
        b (float) : La valeur du parametre b.
        u0 (float) : La valeur initiale de u (v part de V0).
        dt (float) : Le pas de temps.
        duration (float) : La durée de la simulation.

    Retour
    ------
        tuple (time, u, v) : le vecteur de temps et les valeurs de u et v à chaque instant.
    """
    # Vecteur de temps et vecteurs vides qui seront remplis au fur et à mesure.
    time = np.arange(0,duration+dt,dt)
    u = np.empty_like(time)
    v = np.empty_like(time)
    u[0],v[0] = u0,V0 # Conditions initiales.

    for i in range(1,len(time)):
        ui, vi = u[i -1],v[i - 1] # Valeurs au pas précédent.
        # 1. calcul des pentes au début du pas
        du1,dv1 = reaction(ui,vi,b)
        # 2. calcul des pentes au milieu du pas
        du2,dv2 = reaction(ui + dt * du1 / 2, vi + dt * dv1 /2, b)
        # 3. Mise à jour avec la pente du milieu
        u[i] = ui + dt * du2
        v[i] = vi + dt * dv2

    return time,u,v

def laplacian(y):
    """
    Calcule le Laplacien discret de y le long du tube (un point d'espace = 1).

    Parametres
    ----------
        y (np.array) : Les valeurs d'une variable (u ou v) en chaque point du tube.

    Retour
    ------
        np.array de même taille que y contenant le Laplacien en chaque point.
    """
    # Laplacien est la somme des dérivées secondes d'une fonction. En 1D (sur une ligne ou un tube), il se résume à la dérivée seconde par rapport à l'espace.
    # On recopie la valeur du bord de chaque côté (mode "edge") : la pente est nulle aux extrémités, donc rien n'entre ni ne sort du tube (bords sans flux).
    y_extended = np.pad(y,1,mode="edge")
    return y_extended[2:] -2 * y + y_extended[:-2] #(point de droite) - 2 * (point actuel) + (point de gauche)

def simulate_tube(u0,b,D,duration,dt,reaction_val=True,save_every=1):
    """
    Simule le tube entier (réaction + diffusion) avec la méthode d'Euler explicite.

    Parametres
    ----------
        u0 (np.array) : La valeur initiale de u en chaque point du tube (v part de V0 partout).
        b (float ou np.array) : La valeur du parametre b, identique partout ou propre à chaque point.
        D (float) : Le coefficient de diffusion.
        duration (float) : La durée de la simulation.
        dt (float) : Le pas de temps.
        reaction_val (bool) : True pour inclure la réaction, False pour la diffusion seule.
        save_every (float) : L'intervalle de temps entre deux états enregistrés.

    Retour
    ------
        np.array frames[temps, position] contenant u aux instants enregistrés.
    """

    u = u0.copy()
    v = np.full_like(u0,V0)
    frames = [u]

    for step in range(1, round(duration/dt) + 1):
        du,dv = reaction(u,v,b) if reaction_val else (0,0) 
        # Pas d'Euler : nouvelle valeur = ancienne + dt * (réaction + diffusion)
        u,v = u + dt * (du + D * laplacian(u)), v + dt * (dv + D * laplacian(v))
        if step % round(save_every/dt)==0:
            frames.append(u)
    return np.array(frames) # Frames[time,position]


def initial_trigger(position,width):
    """
    Crée la condition initiale des figures 3 et 4 : un pic au centre du tube.

    Parametres
    ----------
        position (np.array) : Les positions des points du tube.
        width (float) : La largeur de la zone activée.

    Retour
    ------
        np.array valant 1.0 (état haut) du pic et -0.6 (repos) ailleurs.
    """
    return np.where(abs(position) <= width/2, 1.0, -0.6)

def save(fig,name):
    """
    Enregistre une figure dans le dossier OUTPUT puis la ferme pour libérer la mémoire.

    Parametres
    ----------
        fig (matplotlib.figure.Figure) : La figure à enregistrer.
        name (str) : Le nom du fichier image.
    """
    fig.savefig(OUTPUT/name)
    plt.close(fig)

# Les trois régimes locaux (b, nom) étudiés dans le projet.
regimes = [(2, "Bistable"), (1.5, "Excitable"), (1, "Oscillatory")]

# ----- Figure 3
# Trois types de trigger waves : on compare chaque régime sans (D = 0) et avec (D = 1) diffusion, à partir d'un centrale activée.
position = np.arange(-200,201) # Tube de 401 points.
u0 = initial_trigger(position,width=40) # Pic de 41 points au centre 
oscillatory = np.where(abs(position) <= 20,0.5,1.0)
cases = [(0, "No reaction"), (2, "Bistable"), (1.5, "Excitable"), (oscillatory, "Oscillatory")]

fig, axes = plt.subplots(2, 4, figsize=(12, 6), sharex=True, sharey=True, constrained_layout=True)

for column, (b,title) in enumerate(cases):
    for row, D in enumerate([0,1]):
        u = simulate_tube(u0, b, D, duration=400, dt=0.05, reaction_val=title != "No reaction")
        image = axes[row, column].imshow(u.T, origin="lower", aspect="auto", cmap="jet",extent=[0, 400, -200, 200], vmin=-1.5, vmax=1.5)
        axes[row, column].set(title=f"{title}, D={D}")

axes[0, 0].set(ylabel="Position")
axes[1, 0].set(ylabel="Position")
for ax in axes[1]:
    ax.set(xlabel="Time")
fig.colorbar(image, ax=axes, label="u")
fig.suptitle("Figure 3 — Three types of trigger waves from coupling the FHN reactions to diffusion.")
save(fig, "figure_3.png")

# ---- Figure 4
# La diffusion peut faire franchir le seuil : on suit un pic étroit en régime bistable, avec et sans réaction, pour une diffusion faible (D = 1) et forte (D = 100).
u0 = initial_trigger(position,width=6) # Pic de 7 points
times = [0.1,1,10,100]
cases = [(1,False,"Diffusion only"),(100,False,"Diffusion only"),
         (1,True,"Diffusion + reaction"),(100,True,"Diffusion + reaction")]

fig, axes = plt.subplots(4, 4, figsize=(12, 8), sharex=True, sharey=True, constrained_layout=True)

for column,(D,reaction_val,title) in enumerate(cases):
    u = simulate_tube(u0,2,D,duration=100,dt=0.05/D,reaction_val=reaction_val,save_every=0.1)

    for row,t in enumerate(times):
        axes[row, column].plot(position, u[round(t / 0.1)], color="firebrick" if reaction_val else "steelblue")
        axes[row, column].axhline(THRESHOLD_fig4, color="k", linestyle=":")  # threshold
        axes[row, column].grid(alpha=0.2)
        axes[row, 0].set(ylabel=f"u  (t={t})")

    axes[0, column].set(title=f"{title}, D={D}", xlim=(-75, 75), ylim=(-1.5, 1.5))
    axes[3, column].set(xlabel="Position")

fig.suptitle("Figure 4 — Diffusion can push the system across the threshold")
save(fig, "figure_4.png")

# ----- Figure 5A : ondes auto-organisées pour plusieurs tailles de bloc.Le tube est découpé en blocs et dans chaque bloc, u0 et b sont tirés au hasard. On regarde si des ondes organisées apparaissent sans aucun déclencheur extérieur.

position = np.arange(-500, 501)

fig, axes = plt.subplots(4, 1, figsize=(11, 11), sharex=True, constrained_layout=True)
for ax, taille_bloc in zip(axes, [10, 50, 100, 200]):
    rng = np.random.default_rng(42) # graine fixe
    nb_blocs = len(position) // taille_bloc + 1

    # Une valeur tirée par bloc, répétée taille_bloc fois, puis coupée à la longueur du tube.
    u0 = np.repeat(rng.uniform(-1,1,nb_blocs),taille_bloc)[:len(position)]
    b  = np.repeat(rng.uniform(0.5,1,nb_blocs),taille_bloc)[:len(position)]

    u = simulate_tube(u0, b, D=1, duration=3000, dt=0.1, save_every=5)
    image = ax.imshow(u.T, origin="lower", aspect="auto", cmap="jet",
                      extent=[0, 3000, -500, 500], vmin=-1.5, vmax=1.5)
    ax.set(title=f"taille_bloc = {taille_bloc}", ylabel="Position")

axes[-1].set(xlabel="Time")
fig.colorbar(image, ax=axes, label="u")
fig.suptitle("Figure 5A — Self-organizing waves (u0 et b aléatoires)")
save(fig, "figure_5A.png")


# ----- Figure 5B : effet séparé de u0 et de b
# En 5A, u0 et b sont aléatoires en même temps. Ici on n'en fait varier qu'un seul à la fois . Attendu : 
#  u0 seul -> le désordre initial s'efface, les ondes finissent synchronisées.
#  b seul  -> les zones à b faible (période plus courte) deviennent des pacemakers qui imposent des ondes régulières et stables.

cas_5B = [("u0_seul", "seul u0 varie (b = 0.75)"), ("b_seul", "seul b varie (u0 = -0.6)")]

for nom, titre in cas_5B:
    fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True, constrained_layout=True)
    for ax, taille_bloc in zip(axes, [10, 50, 200]):
        rng = np.random.default_rng(42) # graine fixe
        nb_blocs = len(position) // taille_bloc + 1

        if nom == "u0_seul":
            u0 = np.repeat(rng.uniform(-1, 1, nb_blocs), taille_bloc)[:len(position)]
            b = 0.75
        else:
            u0 = np.full(len(position), -0.6)
            b = np.repeat(rng.uniform(0.5, 1, nb_blocs), taille_bloc)[:len(position)]

        u = simulate_tube(u0, b, D=1, duration=3000, dt=0.1, save_every=5)
        image = ax.imshow(u.T, origin="lower", aspect="auto", cmap="jet",
                          extent=[0, 3000, -500, 500], vmin=-1.5, vmax=1.5)
        ax.set(title=f"taille_bloc = {taille_bloc}", ylabel="Position")

    axes[-1].set(xlabel="Time")
    fig.colorbar(image, ax=axes, label="u")
    fig.suptitle(f"Figure 5B — Ondes auto-organisées : {titre}")
    save(fig, f"figure_5B_{nom}.png")


# ----- Figure 5C : effet du pas de temps dt sur la stabilité de la simulation
# Même configuration que la 5A (u0 et b aléatoires, taille_bloc = 50), seul dt change. Attendu : 
# dt = 0.01 sert de référence 
# dt = 0.1 donne presque le même motif ;
# dt = 0.4 reste stable mais le motif est sensiblement différent ;
# dt = 0.5 la simulation explose.

taille_bloc = 50
rng = np.random.default_rng(42) # graine fixe
nb_blocs = len(position) // taille_bloc + 1
u0 = np.repeat(rng.uniform(-1, 1, nb_blocs), taille_bloc)[:len(position)]
b  = np.repeat(rng.uniform(0.5, 1, nb_blocs), taille_bloc)[:len(position)]

fig, axes = plt.subplots(4, 1, figsize=(11, 11), sharex=True, constrained_layout=True)
for ax, dt in zip(axes, [0.01, 0.1, 0.4, 0.5]):
    with np.errstate(all="ignore"):  # dt = 0.5 diverge : on coupe les warnings d'overflow
        u = simulate_tube(u0, b, D=1, duration=3000, dt=dt, save_every=4)
    image = ax.imshow(u.T, origin="lower", aspect="auto", cmap="jet",
                      extent=[0, 3000, -500, 500], vmin=-1.5, vmax=1.5)
    etat = "diverge, zone blanche" if np.isnan(u).any() else "stable"
    ax.set(title=f"dt = {dt}  (D·dt = {dt} : {etat})", ylabel="Position")

axes[-1].set(xlabel="Time")
fig.colorbar(image, ax=axes, label="u")
fig.suptitle(f"Figure 5C — Effet du pas de temps dt (taille_bloc = {taille_bloc})")
save(fig, "figure_5C_pas_de_temps.png")



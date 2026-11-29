# Arthur GRIOT et David Ndjabengue Doumbeneny 

from sympy import symbols, solve
import matplotlib.pyplot as plt
import numpy as np



# Parameters and initial conditions
type = {'Bistability' : 2,
        'Excitable' : 1.5,
        'Oscillatory' : 1}
un0 = -0.35 # u0 "négatif" bleue, inférieur au seuil.
up0 = -0.25 # u0 "positif" rouge, supérieur au seuil.
v0 = -0.3


E =  0.36 # 0.01
A = 0.1

# Trouver les points stable
def jacobian(u, eps, b): # v n'est pas utiliser car il est résolus dans les équations jacobienne de notre système.
    """
    Calcul la jacobienne en un point, ce qui permet de déterminer la stabilité de de notre point.
    
    Parametres
    ----------
        u (float) : La valeur de u.
        eps (float) : La valeur du parametre eps.
        b (float) : La valeur du parametre b.
    
    Retour
    ------
        np.array contenant les résultats des équations de la jacobienne.
    """
    return np.array([
        [1 - 3*u**2, -1],
        [eps, -eps*b]
    ])

# Vecteur de temps.
dt = 0.01  
t_init = 0
t_end = 400
t = np.arange(t_init, t_end, dt) 
N = len(t)  
threshold = [v0 for _ in t]

# Les plots.
fig, axs = plt.subplots(3, 2, figsize=(6, 6))

pi = 0 # coordonée du plot.
for experiment, b in type.items():
    # Initialisation des vecteurs
    U = np.zeros((2, N))  # On a à la fois la valeur pour up0 et un0 que l'on garde dans la même matrice.
    V = np.zeros((2, N))

    # On prend toutes les premiere valeurs et on leur donne leur valeurs initial.
    U[0, 0] = un0  
    U[1, 0] = up0
    V[0, 0] = v0
    V[1, 0] = v0

    # On simule notre système en remplissant nos vecteurs avec nos équations
    for i in range(1, N):
        U[0, i] = U[0, i - 1] + (U[0, i - 1] - U[0, i - 1] ** 3 - V[0, i - 1]) * dt
        V[0, i] = V[0, i - 1] + E * (U[0, i - 1] - b * V[0, i - 1] + A) * dt

        U[1, i] = U[1, i - 1] + (U[1, i - 1] - U[1, i - 1] ** 3 - V[1, i - 1]) * dt
        V[1, i] = V[1, i - 1] + E * (U[1, i - 1] - b * V[1, i - 1] + A) * dt

    # Visualisation des données
    # Figure 1 gauche :  u en fonction du temps
    pj = 0 # A gauche.
    axs[pi, pj].plot(t, U[0, :], 'b-', label = 'u > -0.3',  linewidth = 2)  # Courbe bleu.
    axs[pi, pj].plot(t, U[1, :], 'r-', label = 'u < -0.3') # Courbe rouge.
    axs[pi, pj].plot(t, threshold, 'k--') # Seuil noir en pointillé.
    axs[pi, pj].set_xlim((0, t_end))
    axs[pi, pj].set_ylim((-1.5, 1.5))
    axs[pi, pj].set_xlabel('Temps (s)')
    axs[pi, pj].set_ylabel('$u$')

    # Figure 1 droite :  u en fonction de v
    pj = 1 # A droite.

    # Calcul de la localisation des points.
    # Resolution du systeme d equations avec sympy.
    u, v = symbols('u v')
    eq1 = u - u**3 - v
    eq2 = E * (u -  b*v + A)
    solutions_sympy = solve([eq1, eq2], [u, v])
    sympy_u = []
    sympy_v = []
    for u, v in solutions_sympy:
        # On transforme les nombres complexes Sympy en nombre complexes python pour faciliter leur manip
        u = complex(u)
        v = complex(v)
        # Probleme Sympy ferait de legeres erreures transformant des nombre reel en nombre complexes avec un tres faible partie imaginaire I (<10**-10)
        if max((abs(u.imag), abs(v.imag))) < 10 ** -10:
            sympy_u.append(u.real)
            sympy_v.append(v.real)
    # Rendre la stabilité des points differenciable.
    colors = []
    for solution in solutions_sympy:
        u_star = complex(solution[0])
        v_star = complex(solution[1])

        J = jacobian(u_star, E, b)

        eigenvalues = np.linalg.eigvals(J)
        # On différencie la couleurs des points en foctions du type stable ou pas.
        if max((abs(u_star.imag), abs(v_star.imag))) < 10 ** -10:
            if np.any(eigenvalues.real > 0) and np.any(eigenvalues.real < 0):
                colors.append('white')

            elif np.all(eigenvalues.real < 0):
                colors.append('black')

            elif np.all(eigenvalues.real > 0):
                colors.append('white')

    # Champ de vectoriel.
    u_axis_arrows = np.linspace(-1.5, 1.5, num = 25)
    v_axis = np.linspace(-1, 1, num = 25)
    # Créé les points de départ de chaque flêches.
    x_arrows, y_arrows = np.meshgrid(v_axis, u_axis_arrows)
    # Calcul le point d'arriver de chaque flêche.
    y_direction = (y_arrows - y_arrows ** 3 - x_arrows) * dt
    x_direction =  E * (y_arrows - b * x_arrows + A) * dt
    # Créé la représentation graphique de chaque flêche avec un gradient en fonction de l'angle.
    axs[pi, pj].quiver(x_arrows, y_arrows,  x_direction, y_direction, np.arctan2(y_direction, x_direction), alpha = 0.9)

    # Création de l'axe des ordonnées pour pouvoir calculer nos fonction v = f(u)
    # Utiliser u = f(v) pause des problèmes avec la représentation graphique car plusieur valeurs de u par v.
    u_axis = np.linspace(-1.5, 1.5) # créer un array de -1.5 a 1.5
    # grey curve, u-nullcline, u - u ** 3 - v = 0 => v = u - u ** 3 
    u_null = u_axis - u_axis ** 3 # Où u_null équivaut à l'axe v
    # black line , vnullcline, E(u - bv + a) = 0 => Eu - Ebv + Ea = 0 => Eu + Ea = Ebv => u + a = bv => v = (u + a) / b 
    v_null = (u_axis + A) / b
    axs[pi, pj].plot(u_null, u_axis, 'grey',label = 'u null')
    axs[pi, pj].plot(v_null, u_axis, 'k',label = 'v null')
    axs[pi, pj].plot(V[0,:], U[0, :], 'b-', label = 'u > -0.3', linewidth = 2)  # La trajectoire bleu.
    axs[pi, pj].plot(V[1,:], U[1, :], 'r-', label = 'u < -0.3')  #  La trajectoire rouge.
    axs[pi, pj].scatter(x=sympy_v, y=sympy_u, s=20, facecolors=colors, edgecolors="black", linewidths=1.5, zorder = 4) # Créé les point balances zorder define the depth localisation of the plot, putting it to 4 puts the point in front. 
    axs[pi, pj].set_xlim((-1, 1)) # zoom -0.3, 0.0
    axs[pi, pj].set_ylim((-1.5, 1.5)) # zoom 1.05, 1.15
    axs[pi, pj].set_xlabel('$v$')
    axs[pi, pj].set_ylabel('$u$')
    #axs[pi, pj].legend()  # Add the legend (correpsonding to the labels above).

    pi += 1 # On passe a la ligne suivante.

# Titre dans chaque sous-graphique
fig.text(
    0.03,                       # Position horizontale
    0.84,          # Position verticale centrée sur la ligne
    'Bistable\n' + r"($\boldsymbol{b}$ = 2)",
    fontweight='bold',
    rotation=90,
    va='center',
    ha='center'
)
fig.text(
    0.03,                       # Position horizontale
    0.53,          # Position verticale centrée sur la ligne
    "Excitable\n" + r"($\boldsymbol{b}$ = 1.5)",
    fontweight='bold',
    rotation=90,
    va='center',
    ha='center'
)
fig.text(
    0.03,           # Position horizontale
    0.21,          # Position verticale centrée sur la ligne
    "Oscillatoire\n" + r"($\boldsymbol{b}$ = 1)",
    fontweight='bold',
    rotation=90,
    va='center',
    ha='center'
)

fig.tight_layout(pad=3, h_pad=1.08, w_pad=1.08) # prevent overlap of xlabel and title.
fig.savefig("Fig_1_types_reactions", dpi = 300)

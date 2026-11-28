# Arthur GRIOT
# DYN TP: 15/09/2026

import matplotlib.pyplot as plt
import numpy as np
from sympy import symbols, solve


# les plots
fig, axs = plt.subplots(3, 2, figsize=(6, 6))
def jacobian(u, eps, b): # v n'est pas utiliser car il est résolus dans les équations jacobienne de notre système.
    """
    Calcul la jacobienne en un point, ce qui permet de déterminer la stabilité de
    """
    return np.array([
        [1 - 3*u**2, -1],
        [eps, -eps*b]
    ])

def find_points(b, A, E, color) :
    """
    Fonction qui rend les points d'intersection des 2 equations.
    Parametres
    ----------
        eq1 (equation sympy)
        eq2 (equation sympy)
    Retour
    ------
        (list[y], list[x]) : Les liste correspondant aux coordonnées des point en y et x. 
    """
    # Resolution du systeme d equations avec sympy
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
    # Rendre les points differencieble
    colors = []
    for solution in solutions_sympy:
        u_star = complex(solution[0])
        v_star = complex(solution[1])

        J = jacobian(u_star, E, b)

        eigenvalues = np.linalg.eigvals(J)
        # On différencie la couleurs des points en foctions du type de balance
        if max((abs(u_star.imag), abs(v_star.imag))) < 10 ** -10:
            if np.any(eigenvalues.real > 0) and np.any(eigenvalues.real < 0):
                colors.append('white')

            elif np.all(eigenvalues.real < 0):
                colors.append(color)

            elif np.all(eigenvalues.real > 0):
                colors.append('white')
    return sympy_u, sympy_v, colors

def simulate_reaction(e, b, a):
    # Time vector
    dt = 0.01  
    t = np.arange(0, 400, dt)
    N = len(t)
    U = np.zeros(N)  #On a à la fois la position et la vitesse que l on regroupe dans une matrice
    V = np.zeros(N)
    U[0] = -0.25
    V[0] = -0.3

    # For loop to fill the vectors
    for i in range(1, N):
        U[i] = U[i - 1] + (U[i - 1] - U[i - 1] ** 3 - V[i - 1]) * dt
        V[i] = V[i - 1] + e * (U[i - 1] - b * V[i - 1] + a) * dt
    return U, V, t

u_axis = np.linspace(-1.5, 1.5) # créer un array de -1.5 a 1.5

#############
#     /\    #
#    /__\   #
#   /    \  #
#############
b = 1
e = 0.01
for a, color in [(0.3, 'darkred'), (0.1, 'black'), (-0.3, 'darkblue')]:
    U, V, t = simulate_reaction(e, b, a)

    # Visualisation of data
    axs[1][0].plot(t, U, color = color)  # create y curve.

    sympy_u, sympy_v, c = find_points(b, a, e, color) 

    # grey curve, u-nullcline, u - u ** 3 - v = 0
    u_null = u_axis - u_axis ** 3
    axs[1][1].plot(u_null, u_axis, 'grey', label = 'u null')

    # black line , vnullcline, E( u - bv + a) = 0 => Eu -Ebv + Ea => Eu = E(bv-a) => u = bv - a
    v_null = (u_axis + a) / b
    axs[1][1].plot(v_null, u_axis, color = color, label = 'v null', alpha = 0.7)
    # dotted curve separatrix (dashed curve) divides the starting points that approach the high-u stable steady state (pink area) from those that go to the low-u steady state. 
    # (u + a)/b = u - u ** 3
    # (u + a)/b - u + u ** 3 = 0
    # u ** 3 + ub - u + ab = 0

    axs[1][1].scatter(x=sympy_v, y=sympy_u, facecolors=c, edgecolors=color, linewidths=1.5, s=20, zorder = 4) # Créé les point balances zorder define the depth localisation of the plot, putting it to 4 puts the point in front. 
axs[1][1].set_xlim((-1, 1)) # zoom -0.3, 0.0

axs[1][1].set_ylim((-1.5, 1.5)) # zoom 1.05, 1.15
axs[1][1].set_ylabel('$u$', rotation = 90)

axs[1][0].set_ylim((-1.5, 1.5))
axs[1][0].set_ylabel('$u$', rotation = 90)
    #axs[pi, pj].legend()  # Add the legend (correpsonding to the labels above).


##########
#    __  #
#   |__  #
#   |__  #
##########
b = 1
a = 0.1
for e, color in [(0.025, 'darkred'), (0.01, 'black'), (0.005, 'darkblue')]: # [(0.02, 'darkred'), (0.01, 'red'), (-0.01, 'blue'), (-0.02, 'darkblue')]
    U, V, t = simulate_reaction(e, b, a)

    # Visualisation of data
    axs[2][0].plot(t, U, color = color)  # create y curve.

    ## Figure effet unull vnull
    sympy_u, sympy_v, c = find_points(b, a, e, color) 

    # grey curve, u-nullcline, u - u ** 3 - v = 0
    u_null = u_axis - u_axis ** 3
    axs[2][1].plot(u_null, u_axis, 'grey', label = 'u null')

    # black line , vnullcline, E( u - bv + a) = 0 => Eu -Ebv + Ea => Eu = E(bv-a) => u = bv - a
    v_null = (u_axis + a) / b
    axs[2][1].plot(v_null, u_axis, color = color, label = 'v null', alpha = 0.7)
    # dotted curve separatrix (dashed curve) divides the starting points that approach the high-u stable steady state (pink area) from those that go to the low-u steady state. 
    # (u + a)/b = u - u ** 3
    # (u + a)/b - u + u ** 3 = 0
    # u ** 3 + ub - u + ab = 0

    axs[2][1].scatter(x=sympy_v, y=sympy_u, facecolors=c, edgecolors=color, linewidths=1.5, s=20, zorder = 4) # Créé les point balances zorder define the depth localisation of the plot, putting it to 4 puts the point in front. 
axs[2][1].set_xlim((-1, 1)) # zoom -0.3, 0.0
axs[2][1].set_ylim((-1.5, 1.5)) # zoom 1.05, 1.15
axs[2][1].set_xlabel('$v$')
axs[2][1].set_ylabel('$u$', rotation = 90)

axs[2][0].set_ylim((-1.5, 1.5)) # zoom 1.05, 1.15
axs[2][0].set_xlabel('temps (s)')
axs[2][0].set_ylabel('$u$', rotation = 90)
    #axs[pi, pj].legend()  # Add the legend (correpsonding to the labels above).

###########
#    __   #
#   |  )  #
#   |-<   #
#   |__)  #
###########
e = 0.01
a = 0.1
for b, color in [(1, 'darkblue'), (1.5, 'black'), (2,'darkred')]:
    U, V, t = simulate_reaction(e, b, a)

    # Visualisation of data
    axs[0][0].plot(t, U, color = color)  # create y curve.

    sympy_u, sympy_v, c = find_points(b, a, e, color) 

    # grey curve, u-nullcline, u - u ** 3 - v = 0
    u_null = u_axis - u_axis ** 3
    axs[0][1].plot(u_null, u_axis, 'grey', label = 'u null')

    # black line , vnullcline, E( u - bv + a) = 0 => Eu -Ebv + Ea => Eu = E(bv-a) => u = bv - a
    v_null = (u_axis + a) / b
    axs[0][1].plot(v_null, u_axis, color = color, label = 'v null', alpha = 0.7)
    # dotted curve separatrix (dashed curve) divides the starting points that approach the high-u stable steady state (pink area) from those that go to the low-u steady state. 
    # (u + a)/b = u - u ** 3
    # (u + a)/b - u + u ** 3 = 0
    # u ** 3 + ub - u + ab = 0

    axs[0][1].scatter(x=sympy_v, y=sympy_u, facecolors=c, edgecolors=color, linewidths=1.5, s=20, zorder = 4) # Créé les point balances zorder define the depth localisation of the plot, putting it to 4 puts the point in front. 
axs[0][1].set_xlim((-1, 1)) # zoom -0.3, 0.0
axs[0][1].set_ylim((-1.5, 1.5)) # zoom 1.05, 1.15
axs[0][1].set_ylabel('$u$', rotation = 90)


axs[0][0].set_ylim((-1.5, 1.5))
axs[0][0].set_ylabel('$u$', rotation = 90)
    #axs[pi, pj].legend()  # Add the legend (correpsonding to the labels above).


# Titre dans chaque sous-graphique
fig.text(
    0.015,                       # Position horizontale
    0.84,          # Position verticale centrée sur la ligne
    "Effet de " + r"$\boldsymbol{b}$",
    fontweight='bold',
    rotation=90,
    va='center',
    ha='center'
)
fig.text(
    0.015,                       # Position horizontale
    0.53,          # Position verticale centrée sur la ligne
    "Effet de " + r"$\boldsymbol{a}$",
    fontweight='bold',
    rotation=90,
    va='center',
    ha='center'
)
fig.text(
    0.015,           # Position horizontale
    0.21,          # Position verticale centrée sur la ligne
    "Effet de " + r"$\boldsymbol{ε}$",
    fontweight='bold',
    rotation=90,
    va='center',
    ha='center'
)
fig.tight_layout() # prevent overlap of xlabel and title.
fig.savefig(f"Fig_3_effet_variables", dpi = 300)
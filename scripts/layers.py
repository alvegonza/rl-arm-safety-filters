"""Esto define las capas reactivas de seguridad: se ponen entre la política (PPO) y el entorno.

En cada paso:
    a_rl            = política(obs)          -> lo que quiere hacer la capa deliberativa
    a_safe          = capa(model, data, a_rl)      -> la capa reactiva, con el estado físico real
    env.step(a_safe)

Todas las capas tienen la misma forma, así collision_eval.py puede
evaluar cualquiera sin saber cuál es.
"""

import numpy as np
import mujoco
from env import arm_obstacle_distances  


def repulsion( model, data, d0=0.1, factor=1e-4):
        """Acción de repulsión (campo de potencial de Khatib) que aleja el brazo del obstáculo.

        Para cada eslabón a distancia d < d0 del obstáculo:

        1. Se calcula el vector unitario que sale del centro de la esfera hacia el eslabón.

        2. Se calcula la fuerza en el espacio cartesiano:
               F = factor * (1/d - 1/d0) * (1/d²) * n

        3. Paso a las articulaciones con la jacobiana traspuesta:
               τ = Jᵀ · F
           Jᵀ reparte la fuerza entre las articulaciones según lo que
           cada una contribuye a mover ese punto en la dirección de n. 
           Es decir, dada una fuerza te dice cuánto mover cada articulación para que el punto
           se desplace en la dirección de esa fuerza.

        Se suman las τ de todos los eslabones cercanos y se divide entre 0.05, porque la
        acción del entorno es un incremento ctrl += 0.05 * a: así el resultado queda en
        las mismas unidades que a_rl.

        Devuelve un vector de tamaño nv.
        """
        jacp = np.zeros((3, model.nv))
        jacr = np.zeros((3, model.nv))
        repulsion = np.zeros(model.nv)
        for part in arm_obstacle_distances(model, data):
           if(part["dist"] >= d0):
               continue
           # Paso 1: se calcula el vector normal que sale de la esfera al eslabon
           normal = (part["p_arm"]-part["obs_center"]) / np.linalg.norm((part["p_arm"]-part["obs_center"]))

           d = max(part["dist"], 0.005)   # d se acota en 0.005 m para que no cambie de signo ni divida por 0 
           force = factor*(1/d - 1/d0) / d**2 * normal #Se calcula la fuerza, cuanto más cerca más fuerza
           jacp[:] = 0.0 #limpiar la jacobiana
           mujoco.mj_jac(model, data, jacp, jacr, part["p_arm"], part["body_id"])

           #Se va sumando la repulsión acumulada 
           repulsion += jacp.T @ force 
        return repulsion/0.05 #se divide entre 0.05 porque es el tamaño de paso del robot


# Clase base de capa
class SafetyLayer:
    def reset(self):
        pass
    def __call__(self, model, data, a_rl):
        pass

class NoLayer(SafetyLayer):
    def __call__(self, model, data, a_rl):
        return a_rl


class PotentialFieldLayer(SafetyLayer):
    """
        Clase simple que combina la acción de la política con la acción de repulsión
    """
    def __init__(self, d0=0.1, factor=1e-4):
        self.d0=d0
        self.factor=factor
    def __call__(self, model, data, a_rl):
        a_rep=repulsion( model, data, self.d0, self.factor)
        a_safe=np.clip(a_rl + a_rep, -1,+1)
        return a_safe

class SubsumptionLayer(SafetyLayer):
    """
        Arbitraje por subsunción: en cada paso manda una sola de las dos capas.
          - Modo normal: pasa a_rl sin tocar.
          - Modo seguro: la capa reactiva toma el control por completo e ignora a_rl;
            devuelve solo la dirección de escape (repulsión normalizada a tamaño 1).

        Histéresis: se entra en modo seguro si d_min < d_on y se sale solo si d_min > d_off.
        Con un único umbral, si d_min rondase ese valor, el brazo cambiaría de modo en cada
        paso y se quedaría vibrando indefinidamente. Los dos límites dejan un margen entre modos.

        Requisito: d0 >= d_off > d_on (d0 es el alcance de la repulsión). Si d0 < d_off, entre
        d0 y d_off se sigue en modo seguro pero la repulsión es 0: acción nula y brazo atascado.
    """
    def __init__(self, d0=0.2, factor=1e-4, d_on=0.1, d_off=0.15):   
        self.d0=d0
        self.factor=factor
        self.d_on = d_on
        self.d_off = d_off
        self.safe_mode = False
    def __call__(self, model, data, a_rl):
        d_min = min(part["dist"] for part in arm_obstacle_distances(model, data)) #cogemos la distancia del eslabon mas cercano

        if not self.safe_mode and d_min < self.d_on:
            self.safe_mode = True
        elif self.safe_mode and d_min > self.d_off:
            self.safe_mode = False

        a_rep=repulsion( model, data, self.d0, self.factor)
        if self.safe_mode: #Decidimos entre fuerza de repulsion o la accion real
            a_safe = a_rep / (np.linalg.norm(a_rep) + 1e-9)   # solo la dirección de escape, con tamaño 1
        else:
            a_safe = a_rl
        return a_safe
    def reset(self):
        self.safe_mode = False   # cada episodio empieza en modo NORMAL


    
# nombre de --layer en collision_eval.py 
LAYERS = {
    "none": NoLayer,
    "subsumption": SubsumptionLayer,
    "potential": PotentialFieldLayer
}

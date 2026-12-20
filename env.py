import gymnasium as gym
import numpy as np
import mujoco                      
from pathlib import Path

# geoms del brazo que pueden chocar con el obstáculo (los nombres están en arm.xml)
ARM_GEOMS = ("upper_arm", "forearm", "wrist_link", "tip")
# donde se aparca la esfera cuando el escenario no tiene obstáculo
OBSTACLE_PARKED = np.array([0.0, 0.0, -1.0])


def arm_obstacle_distances(model, data, distmax=1.0):
    """Distancia con signo de cada eslabón a la esfera obstáculo (negativa = choque).

    Devuelve una lista con un dict por eslabón:
      dist        distancia superficie-superficie en metros 
      p_arm       punto del brazo más cercano a la esfera 
      body_id     body al que pertenece el eslabón 
      obs_center  centro de la esfera

    """
    obs_geom = model.geom("obstacle").id
    obs_center = data.geom_xpos[obs_geom].copy()   # copia: geom_xpos es una vista que mj_step sobrescribe
    fromto = np.zeros(6)
    out = []
    for name in ARM_GEOMS:
        g = model.geom(name).id
        fromto[:] = 0.0
        d = mujoco.mj_geomDistance(model, data, g, obs_geom, distmax, fromto)
        out.append({
            "dist": float(d),
            "p_arm": fromto[:3].copy(),
            "body_id": int(model.geom_bodyid[g]),
            "obs_center": obs_center,
        })
    return out


class ArmEnv(gym.Env):
    # render_fps = 1/(0.002*20) = 25,
    # que es la frecuencia a la que decide el agente
    metadata = {"render_modes": ["rgb_array"], "render_fps": 25}

    # leo todo lo que me interesa de data y lo devuelvo con nombre, así step() coge
    # lo que necesita para la recompensa sin andar con índices del vector de obs
    def _get_state(self):

        joint_angles = self.data.qpos[self.joint_qpos_idx].copy()
        joint_vels   = self.data.qvel[self.joint_qvel_idx].copy()

        tip_pos = self.data.site_xpos[self.tip_site_id].copy()                 # x, y, z

        goal_xyz = self.data.mocap_pos[self.goal_idx].copy()
        goal_tip_diff = goal_xyz - tip_pos #Metemos diferencia entre goal y la punta del brazo

        return {
            "joint_angles":   joint_angles,     # 4 valores (ángulos)
            "joint_vels":     joint_vels,       # 4 valores (velocidades)
            "tip_pos":        tip_pos,          # 3 valores
            "goal_xyz":        goal_xyz,          # 3 valores
            "goal_tip_diff":  goal_tip_diff,    # 3 valores
        }

    # junta el dict en el vector que ve la red. 
    def _get_obs(self):
        state = self._get_state()

        obs= np.concatenate([
            state["joint_angles"],     # 4 valores (ángulos)
            state["joint_vels"],       # 4 valores (velocidades)
            state["tip_pos"],          # 3 valores
            state["goal_xyz"],          # 3 valores
            state["goal_tip_diff"],   # 3 valores
        ]).astype(np.float32)

        return obs

    #la función de recompensa de la red
    def reach_reward_func(self, goal_tip_difference):
        distance = np.linalg.norm(goal_tip_difference)   
        value = - distance
        terminate=False
        if (distance < 0.03):                           
            value+=5
            terminate=True
        return value, terminate

    
    def __init__(self, render_mode=None, camera="showcase", render_size=(480, 640)):
        # cargar MjModel/MjData
        self.render_mode = render_mode
        self.camera = camera
        self.render_size = render_size
        self._renderer = None
        self.frame_skip = 20                               # 20 x 0.002 s = 25 Hz de control
        self.max_steps = 150                               # 150 x 0.04 s = 6 s de episodio

        # cargar el modelo
        xml_path = Path(__file__).parent / "assets" / "arm.xml"
        self.model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.data = mujoco.MjData(self.model)

        joint_names = ["yaw", "shoulder", "elbow", "wrist"]
        self.joint_qpos_idx = [self.model.joint(name).qposadr[0] for name in joint_names] #Cogemos los ids apropiados de cada hinge que queremos( no tienen por que estar en posicion consecutiva)
        self.joint_qvel_idx = [self.model.joint(name).dofadr[0] for name in joint_names]
        self.tip_site_id = self.model.site("tip").id       
        self.goal_idx = self.model.body("goal").mocapid[0]
        self.obstacle_idx = self.model.body("obstacle").mocapid[0]
        # pongo el brazo en la postura "home" y llamo a mj_forward para que
        # site_xpos esté calculado; si no, _get_obs() leería posiciones sin actualizar.
        mujoco.mj_resetDataKeyframe(self.model, self.data, self.model.key("home").id)
        mujoco.mj_forward(self.model, self.data)
        # dónde está la punta al empezar cada episodio, para no poner objetivos pegados a ella
        self.home_tip = self.data.site_xpos[self.tip_site_id].copy()

        obs_dim = self._get_obs().size
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(obs_dim,), dtype=np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(4,), dtype=np.float32)


    def reset(self, seed=None, options=None):
        super().reset(seed=seed)    
        
        #la fórmula de donde se coloca el objetivo
        def draw_goal():
            p=self.np_random.uniform(0.1, 0.4)
            angulo=self.np_random.uniform(-1.5, 1.5)
            goal_x = p * np.cos(angulo)     
            goal_y = p * np.sin(angulo)
            goal_z = self.np_random.uniform(0.04,0.35)
            return np.array([goal_x, goal_y, goal_z])

        # options (sirve para cargarlos desde el json directamente):
        #   "goal":      [x, y, z]            objetivo fijo en vez de sortearlo
        #   "obstacle":  [x, y, z]            centro de la esfera obstáculo
        options = options or {}
        if "goal" in options:
            goal_xyz = np.asarray(options["goal"], dtype=float)
        else:
            # sorteo hasta que salga uno válido
            while True:
                goal_xyz = draw_goal()
                shoulder_distance = np.linalg.norm(goal_xyz - (0, 0, 0.17))   # alcance medido desde el hombro, no desde 0,0,0
                home_distance = np.linalg.norm(goal_xyz - self.home_tip)       # que no esté pegado a la punta al empezar
                if 0.15 < shoulder_distance < 0.40 and home_distance >= 0.10:
                    break

        obstacle = options.get("obstacle")

        mujoco.mj_resetDataKeyframe(self.model,self.data, self.model.key("home").id)   #reiniciar el modelo 
        self.data.mocap_pos[self.goal_idx] = goal_xyz
        self.data.mocap_pos[self.obstacle_idx] = OBSTACLE_PARKED if obstacle is None else obstacle
        mujoco.mj_forward(self.model, self.data)
        self.step_counter=0
        obs=self._get_obs()
        info=self._safety_info()
        return obs, info

    # distancia mínima brazo-obstáculo y si hay choque (zona prohibida: d < 0)
    def _safety_info(self):
        d_min = min(p["dist"] for p in arm_obstacle_distances(self.model, self.data))
        return {"d_min": d_min, "collision": d_min < 0.0}

    def step(self, action):
        terminated = truncated = False
        # 1. convertir la acción en objetivos para los servos. La acción es un incremento:
        # muevo cada objetivo como mucho 0.05 rad por paso y lo dejo dentro de su rango
        self.data.ctrl[:]=np.clip(self.data.ctrl + 0.05 * action, self.model.actuator_ctrlrange[:, 0], self.model.actuator_ctrlrange[:, 1])
        # 2. hacer frame_skip pasos de física
        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)
        # 3. calcular observación, recompensa y si ha terminado
        obs = self._get_obs()
        state = self._get_state()
        reward, success = self.reach_reward_func(state["goal_tip_diff"])
        
        self.step_counter+=1
        if success:                             # terminated: ha llegado
            terminated=True
        elif(self.step_counter>=self.max_steps):    # truncated: se acabó el tiempo, no es que haya fallado
            truncated=True
        info={"is_success" : terminated, **self._safety_info()}
        return obs, float(reward), terminated, truncated, info   # float normal, check_env no quiere np.float64

    # devuelve una foto de la escena (alto, ancho, 3) en uint8. El Renderer se crea
    # una sola vez porque crearlo en cada fotograma es lentísimo
    def render(self, camera=None):
        # "both": las dos vistas lado a lado
        if camera == "both":
            return np.hstack([self.render("showcase"), self.render("overhead")])
        if self._renderer is None:
            height, width = self.render_size
            self._renderer = mujoco.Renderer(self.model, height, width)
        self._renderer.update_scene(self.data, camera=camera or self.camera)
        return self._renderer.render()

    # Gymnasium llama a close() al terminar, aquí suelto el contexto gráfico
    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

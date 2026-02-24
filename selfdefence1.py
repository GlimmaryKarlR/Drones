import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.animation as animation

# ==========================================
# TQMT PARAMETERS - PRECISION BEAM VERSION
# ==========================================
N_DRONES = 20
DT = 0.05
LIMIT = 15
STRIKE_RADIUS = 1.3 
BEAM_RADIUS = 0.6    # How close a drone can get to the line before being hit

state_cycle = 0 
target_pos = np.array([0, 0, 0], dtype=float)  # Kinetic Target
beam_origin = np.array([-15, -15, -15], dtype=float) # Threat Source
active_strikers = [] 

# Initial Physics
np.random.seed(42)
pos = np.random.uniform(-10, 10, (N_DRONES, 3))
vel = np.random.uniform(-0.5, 0.5, (N_DRONES, 3))
active_mask = np.ones(N_DRONES, dtype=bool)

def on_click(event):
    global state_cycle, target_pos, active_strikers
    state_cycle = (state_cycle + 1) % 3
    if state_cycle == 1:
        target_pos = np.random.randint(-12, 13, size=3).astype(float)
        living = np.where(active_mask)[0]
        if len(living) >= 2:
            dists = np.linalg.norm(pos[living] - target_pos, axis=1)
            active_strikers = list(living[np.argsort(dists)][:2])
    else:
        active_strikers = []

def rs_logic(current_pos, current_vel, f_count):
    global active_mask, active_strikers
    new_pos = np.zeros_like(current_pos)
    new_vel = np.zeros_like(current_vel)
    
    # State 2 Beam: Originates from corner, tracks swarm center
    living_indices = np.where(active_mask)[0]
    if len(living_indices) > 0:
        swarm_center = np.mean(current_pos[active_mask], axis=0)
    else:
        swarm_center = np.array([0,0,0])
    
    # Define the Beam Vector
    beam_dir = swarm_center - beam_origin
    beam_len = np.linalg.norm(beam_dir)
    beam_unit = beam_dir / (beam_len + 1e-6)

    for i in range(N_DRONES):
        if not active_mask[i]: continue
        
        r_i = current_pos[i]
        v_i = current_vel[i]
        F_V = np.zeros(3)
        
        # --- STATE 2: BEAM EVASION ---
        if state_cycle == 2:
            # Vector math for distance to line segment
            ap = r_i - beam_origin
            proj_len = np.dot(ap, beam_unit)
            projection = beam_origin + proj_len * beam_unit
            dist_to_beam = np.linalg.norm(r_i - projection)
            
            # Hit Detection (if drone is near the line and within length)
            if dist_to_beam < BEAM_RADIUS and 0 < proj_len < beam_len * 1.5:
                active_mask[i] = False
                print(f"TERMINATED: Drone {i} intersected Precision Beam.")
                continue
            
            # Evasion: Move perpendicular to the beam vector
            # Find a vector pointing away from the beam
            escape_vec = r_i - projection
            F_V = 4.0 * escape_vec / (dist_to_beam + 0.1) + np.random.normal(0, 0.5, 3)
        
        elif state_cycle == 1 and i in active_strikers:
            dist_vec = target_pos - r_i
            dist = np.linalg.norm(dist_vec)
            if dist < STRIKE_RADIUS:
                active_mask[i] = False
                active_strikers.remove(i)
                continue
            F_V = 3.5 * dist_vec / (dist + 0.1)
        else:
            # Standard Murmuration
            F_cage = np.zeros(3)
            for ax in range(3):
                if abs(r_i[ax]) > LIMIT - 1.5: F_cage[ax] = -5.0 * np.sign(r_i[ax])
            F_vortex = 0.8 * np.array([-r_i[1], r_i[0], np.sin(f_count*0.1)])
            F_V = F_cage + F_vortex

        # Collision Avoidance
        F_repel = np.zeros(3)
        for j in range(N_DRONES):
            if i == j or not active_mask[j]: continue
            r_ij = r_i - current_pos[j]
            d = np.linalg.norm(r_ij) + 1e-6
            if d < 2.5: F_repel += 6.0 * (r_ij/d) * (2.5/d)**4
                
        total_force = F_V + F_repel
        v_next = (v_i * 0.82) + (total_force * DT)
        
        speed = np.linalg.norm(v_next)
        limit = 5.0 if (i in active_strikers) else 3.0
        if speed > limit: v_next = (v_next / speed) * limit
            
        new_vel[i] = v_next
        new_pos[i] = r_i + v_next * DT * 8.0
        
    return new_pos, new_vel, beam_origin, swarm_center

# --- Visualization ---
fig = plt.figure(figsize=(10, 10))
ax = fig.add_subplot(111, projection='3d')
fig.canvas.mpl_connect('button_press_event', on_click)
f_idx = 0

def update(frame):
    global pos, vel, f_idx
    f_idx += 1
    pos, vel, b_start, b_end = rs_logic(pos, vel, f_idx)
    ax.cla()
    ax.set_xlim([-LIMIT, LIMIT]); ax.set_ylim([-LIMIT, LIMIT]); ax.set_zlim([-LIMIT, LIMIT])
    
    # Render Precision Beam
    if state_cycle == 2:
        # Drawing the line through the swarm
        full_beam_end = b_start + (b_end - b_start) * 2.0
        ax.plot([b_start[0], full_beam_end[0]], 
                [b_start[1], full_beam_end[1]], 
                [b_start[2], full_beam_end[2]], color='red', linewidth=2, alpha=0.8)
        # Threat Origin
        ax.scatter(b_start[0], b_start[1], b_start[2], color='red', s=100, marker='^')

    # Render Survivors
    for i in range(N_DRONES):
        if active_mask[i]:
            c = 'cyan' if (state_cycle == 1 and i in active_strikers) else 'orange' if state_cycle == 2 else 'blue'
            ax.scatter(pos[i,0], pos[i,1], pos[i,2], c=c, s=100, edgecolors='white')

    if state_cycle == 1:
        ax.scatter(target_pos[0], target_pos[1], target_pos[2], color='red', s=200, marker='*')

    ax.set_title(f"STATE {state_cycle} | SURVIVORS: {np.sum(active_mask)}", fontsize=14)
    return ax,

ani = animation.FuncAnimation(fig, update, frames=None, interval=30, cache_frame_data=False)
plt.show()
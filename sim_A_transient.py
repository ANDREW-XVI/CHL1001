import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# 1. Physical Parameters 
# ==========================================
R = 0.01            # Pipe Radius (m)
rho = 1000.0        # Fluid Density (kg/m^3)
K_idx = 0.015       # Consistency Index (Pa.s^n)
n = 0.75            # Flow Behavior Index
K_perm = 1e-6       # Brinkman Permeability (m^2)
dP_dz = 500.0       # Applied Pressure Gradient (Pa/m)

# ==========================================
# 2. Spatial and Temporal Grid
# ==========================================
Nr = 50                     
r = np.linspace(0, R, Nr)   
dr = r[1] - r[0]

dt = 1e-6                   
t_max = 0.5                 
Nt = int(t_max / dt)

v = np.zeros(Nr)            

# Separate history logs for the two different plots
v_history_lines = []              
time_stamps_lines = []
save_times = [0.001, 0.01, 0.05, 0.1, 0.5] 

v_history_contour = []
time_stamps_contour = []

# ==========================================
# 3. FDM Solver Loop
# ==========================================
epsilon = 1e-8  

for step in range(Nt):
    current_time = step * dt
    v_new = np.copy(v)
    
    tau = np.zeros(Nr-1)
    r_half = np.zeros(Nr-1)
    
    for i in range(Nr-1):
        dv_dr = (v[i+1] - v[i]) / dr
        gamma_dot = abs(dv_dr) + epsilon
        eta_app = K_idx * (gamma_dot**(n-1))
        
        tau[i] = eta_app * dv_dr
        r_half[i] = r[i] + dr/2.0
        
    for i in range(1, Nr-1):
        viscous_term = (r_half[i]*tau[i] - r_half[i-1]*tau[i-1]) / (r[i] * dr)
        gamma_dot_node = abs((v[i+1] - v[i-1]) / (2*dr)) + epsilon
        eta_node = K_idx * (gamma_dot_node**(n-1))
        brinkman_drag = (eta_node / K_perm) * v[i]
        
        dv_dt = (1/rho) * (dP_dz + viscous_term - brinkman_drag)
        v_new[i] = v[i] + dv_dt * dt
        
    v_new[0] = v_new[1]  
    v_new[-1] = 0.0      
    
    v = np.copy(v_new)
    
    # 1. Log exactly 5 lines for the Line Graph
    if any(abs(current_time - t) < dt/2 for t in save_times) or step == Nt-1:
        v_history_lines.append(np.copy(v))
        time_stamps_lines.append(current_time)
        
    # 2. Log frequently for a smooth Contour Map (every 50 steps)
    if step % 50 == 0 or step == Nt-1:
        v_history_contour.append(np.copy(v))
        time_stamps_contour.append(current_time)

# ==========================================
# 4. Visualization: Separate High-Res Plots
# ==========================================
# Create mirrored radial array [-R to +R]
r_sym = np.concatenate((-r[::-1][:-1], r))

# ------------------------------------------
# Plot 1: Symmetric Velocity Profile (Line Graph)
# ------------------------------------------
fig1, ax1 = plt.subplots(figsize=(8, 6))

for idx, v_prof in enumerate(v_history_lines):
    v_sym = np.concatenate((v_prof[::-1][:-1], v_prof)) # Mirror velocity
    ax1.plot(r_sym, v_sym, label=f't = {time_stamps_lines[idx]:.3f} s', linewidth=2.5)

ax1.set_title('Transient Velocity Development', fontsize=14, fontweight='bold', pad=15)
ax1.set_xlabel('Radial Distance, r (m)', fontsize=12)
ax1.set_ylabel('Axial Velocity, $v_z$ (m/s)', fontsize=12)
ax1.grid(True, linestyle=':', alpha=0.8)
ax1.legend(loc='lower center', framealpha=0.9)
ax1.set_xlim(-R, R)
ax1.set_ylim(0, max(v_history_lines[-1]) * 1.1)

plt.tight_layout()
plt.savefig('images/sim_A_velocity_profile.png', dpi=300, bbox_inches='tight')
plt.show() # Optional: remove if you don't want the pop-up

# ------------------------------------------
# Plot 2: Spatiotemporal Heatmap (Wide Format)
# ------------------------------------------
# figsize=(14, 5) makes it stretch horizontally
fig2, ax2 = plt.subplots(figsize=(14, 5)) 

time_grid, r_grid = np.meshgrid(np.array(time_stamps_contour), r_sym)

# Mirror contour data
v_matrix = []
for v_prof in v_history_contour:
    v_matrix.append(np.concatenate((v_prof[::-1][:-1], v_prof)))
v_matrix = np.array(v_matrix).T

# Using the requested 'viridis' colormap
contour = ax2.contourf(time_grid, r_grid, v_matrix, levels=100, cmap='viridis')
cbar = fig2.colorbar(contour, ax=ax2, pad=0.02)
cbar.set_label('Axial Velocity, $v_z$ (m/s)', rotation=270, labelpad=20, fontsize=12)

ax2.set_title('Spatiotemporal Evolution Heatmap', fontsize=14, fontweight='bold', pad=15)
ax2.set_xlabel('Time, t (s)', fontsize=12)
ax2.set_ylabel('Radial Distance, r (m)', fontsize=12)
ax2.set_ylim(-R, R)

plt.tight_layout()
plt.savefig('images/sim_A_heatmap.png', dpi=300, bbox_inches='tight')
plt.show() # Optional: remove if you don't want the pop-up
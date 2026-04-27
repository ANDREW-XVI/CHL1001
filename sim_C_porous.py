import numpy as np
import matplotlib.pyplot as plt
import os

if not os.path.exists('images'):
    os.makedirs('images')

# ==========================================
# 1. Physical Parameters (Power-Law Fluid)
# ==========================================
R = 0.01            # Pipe Radius (m)
rho = 1000.0        # Fluid Density (kg/m^3)
K_idx = 0.015       # Consistency Index (Pa.s^n)
n = 0.75            # Flow Behavior Index (Shear-thinning)
dP_dz = 500.0       # Applied Pressure Gradient (Pa/m)

# Permeability values to test: High, Medium, Low
K_perms = [1e-3, 5e-5, 5e-6]  
labels = ['High Permeability', 'Moderate Matrix', 'Dense Porous Matrix']
colors = ['#1f77b4', '#ff7f0e', '#d62728']

# ==========================================
# 2. FDM Solver (Steady-State with Brinkman)
# ==========================================
epsilon = 1e-8  

def solve_porous_steady_state(K_p, nodes=50):
    r = np.linspace(0, R, nodes)
    dr = r[1] - r[0]
    dt = 1e-6
    v = np.zeros(nodes)
    
    for step in range(500000):  
        v_new = np.copy(v)
        tau = np.zeros(nodes-1)
        r_half = np.zeros(nodes-1)
        
        for i in range(nodes-1):
            dv_dr = (v[i+1] - v[i]) / dr
            gamma_dot = abs(dv_dr) + epsilon
            eta_app = K_idx * (gamma_dot**(n-1))
            tau[i] = eta_app * dv_dr
            r_half[i] = r[i] + dr/2.0
            
        for i in range(1, nodes-1):
            viscous_term = (r_half[i]*tau[i] - r_half[i-1]*tau[i-1]) / (r[i] * dr)
            
            # Brinkman Drag Term (using local apparent viscosity)
            gamma_dot_node = abs((v[i+1] - v[i-1]) / (2*dr)) + epsilon
            eta_node = K_idx * (gamma_dot_node**(n-1))
            brinkman_drag = (eta_node / K_p) * v[i]
            
            dv_dt = (1/rho) * (dP_dz + viscous_term - brinkman_drag)  
            v_new[i] = v[i] + dv_dt * dt
            
        v_new[0] = v_new[1]  
        v_new[-1] = 0.0      
        
        if np.max(np.abs(v_new - v)) < 1e-7:
            break
            
        v = np.copy(v_new)
        
    return r, v

# Solve for the three permeability cases
profiles = []
for K in K_perms:
    r_grid, v_prof = solve_porous_steady_state(K)
    profiles.append(v_prof)

# ==========================================
# 3. Visualization 1: 1D Line Overlay
# ==========================================
r_sym = np.concatenate((-r_grid[::-1][:-1], r_grid))

def mirror(v_prof):
    return np.concatenate((v_prof[::-1][:-1], v_prof))

fig1, ax1 = plt.subplots(figsize=(8, 4))

for idx, v_prof in enumerate(profiles):
    ax1.plot(r_sym, mirror(v_prof), label=f'{labels[idx]} ($K = {K_perms[idx]:.1e}$ $m^2$)', color=colors[idx], linewidth=2.5)

ax1.set_title('Simulation C: Flow Choking via Porous Resistance', fontsize=14, fontweight='bold', pad=15)
ax1.set_xlabel('Radial Distance, r (m)', fontsize=12)
ax1.set_ylabel('Axial Velocity, $v_z$ (m/s)', fontsize=12)
ax1.grid(True, linestyle=':', alpha=0.8)
ax1.legend(loc='upper right', framealpha=0.9, fontsize=11)
ax1.set_xlim(-R, R)
ax1.set_ylim(0, max(mirror(profiles[0])) * 1.2)

plt.tight_layout()
plt.savefig('images/sim_C_velocity_profile.png', dpi=300, bbox_inches='tight')

# ==========================================
# 4. Visualization 2: Axial Heatmaps (Side View)
# ==========================================
fig2, axes = plt.subplots(3, 1, figsize=(12, 7), sharex=True)

L_plot = 0.05  
z = np.linspace(0, L_plot, 100)
Z, R_grid_2D = np.meshgrid(z, r_sym)

v_max_global = max(mirror(profiles[0]))
contour_levels = np.linspace(0, v_max_global, 100)

for idx, ax in enumerate(axes):
    V_2D = np.tile(mirror(profiles[idx]), (len(z), 1)).T
    contour = ax.contourf(Z, R_grid_2D, V_2D, levels=contour_levels, cmap='viridis')
    
    ax.axhline(R, color='white', linewidth=2, linestyle='--')
    ax.axhline(-R, color='white', linewidth=2, linestyle='--')
    
    ax.set_title(f'{labels[idx]} ($K_{{perm}} = {K_perms[idx]:.1e}$ $m^2$)', fontsize=12, fontweight='bold', pad=10)
    ax.set_ylabel('Radius, r (m)', fontsize=10)
    ax.set_ylim(-R, R)

axes[-1].set_xlabel('Axial Pipe Length, z (m)', fontsize=12)

fig2.subplots_adjust(right=0.85, hspace=0.4)
cbar_ax = fig2.add_axes([0.88, 0.15, 0.02, 0.7]) 
cbar = fig2.colorbar(contour, cax=cbar_ax)
cbar.set_label('Axial Velocity, $v_z$ (m/s)', fontsize=12)

plt.suptitle('Axial Velocity Restriction in Porous Media', fontsize=16, y=0.98)

plt.savefig('images/sim_C_axial_heatmaps.png', dpi=300, bbox_inches='tight')
plt.show()
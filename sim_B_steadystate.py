import numpy as np
import matplotlib.pyplot as plt
import os

if not os.path.exists('images'):
    os.makedirs('images')

# ==========================================
# 1. Physical Parameters 
# ==========================================
R = 0.01            # Pipe Radius (m)
rho = 1000.0        # Fluid Density (kg/m^3)
dP_dz = 500.0       # Applied Pressure Gradient (Pa/m)

# ==========================================
# 2. Viscosity Models (Rheology)
# ==========================================
epsilon = 1e-8  

def eta_newtonian(gamma_dot):
    return 0.038  

def eta_powerlaw(gamma_dot):
    K_idx = 0.015  
    n = 0.75       
    return K_idx * (gamma_dot**(n-1))

def eta_bingham(gamma_dot):
    mu_p = 0.015   
    tau_0 = 1.2    
    m = 1000       
    return mu_p + (tau_0 / gamma_dot) * (1 - np.exp(-m * gamma_dot))

# ==========================================
# 3. FDM Solver (Relaxation to Steady-State)
# ==========================================
def solve_steady_state(eta_function, R_pipe=R, nodes=50):
    r = np.linspace(0, R_pipe, nodes)
    dr = r[1] - r[0]
    dt = 1e-6
    
    v = np.zeros(nodes)
    
    for step in range(100000):  
        v_new = np.copy(v)
        tau = np.zeros(nodes-1)
        r_half = np.zeros(nodes-1)
        
        for i in range(nodes-1):
            dv_dr = (v[i+1] - v[i]) / dr
            gamma_dot = abs(dv_dr) + epsilon
            
            eta_app = eta_function(gamma_dot)
            tau[i] = eta_app * dv_dr
            r_half[i] = r[i] + dr/2.0
            
        for i in range(1, nodes-1):
            viscous_term = (r_half[i]*tau[i] - r_half[i-1]*tau[i-1]) / (r[i] * dr)
            dv_dt = (1/rho) * (dP_dz + viscous_term)  
            v_new[i] = v[i] + dv_dt * dt
            
        v_new[0] = v_new[1]  
        v_new[-1] = 0.0      
        
        if np.max(np.abs(v_new - v)) < 1e-7:
            break
            
        v = np.copy(v_new)
        
    return r, v

# Solve for all three fluids
r_grid, v_newt = solve_steady_state(eta_newtonian)
_, v_power = solve_steady_state(eta_powerlaw)
_, v_bingham = solve_steady_state(eta_bingham)

# ==========================================
# 4. Visualization 1: 1D Line Overlay
# ==========================================
r_sym = np.concatenate((-r_grid[::-1][:-1], r_grid))

def mirror(v_prof):
    return np.concatenate((v_prof[::-1][:-1], v_prof))

fig1, ax1 = plt.subplots(figsize=(8, 6))

ax1.plot(r_sym, mirror(v_newt), label='Newtonian (Constant Viscosity)', color='#1f77b4', linewidth=2.5)
ax1.plot(r_sym, mirror(v_power), label='Power-Law (Shear-Thinning)', color='#ff7f0e', linewidth=2.5)
ax1.plot(r_sym, mirror(v_bingham), label='Bingham Plastic (Yield-Stress)', color='#2ca02c', linewidth=2.5)

ax1.set_title('Simulation B: Rheological Steady-State Comparison', fontsize=14, fontweight='bold', pad=15)
ax1.set_xlabel('Radial Distance, r (m)', fontsize=12)
ax1.set_ylabel('Axial Velocity, $v_z$ (m/s)', fontsize=12)
ax1.grid(True, linestyle=':', alpha=0.8)
ax1.legend(loc='lower center', framealpha=0.9, fontsize=11)
ax1.set_xlim(-R, R)

# --- CHANGED: Increased the multiplier from 1.1 to 1.5 for more headroom ---
ax1.set_ylim(0, max(mirror(v_newt)) * 1.1) 

plt.tight_layout()
plt.savefig('images/sim_B_velocity_profile.png', dpi=300, bbox_inches='tight')

# ==========================================
# 5. Visualization 2: Axial Heatmaps (Side View)
# ==========================================
fig2, axes = plt.subplots(3, 1, figsize=(12, 7), sharex=True)
titles = ['Newtonian Fluid (Parabolic Profile)', 'Power-Law Fluid (Flattened Profile)', 'Bingham Plastic (Plug-Flow Profile)']
profiles = [v_newt, v_power, v_bingham]

L_plot = 0.05  
z = np.linspace(0, L_plot, 100)
Z, R_grid_2D = np.meshgrid(z, r_sym)

v_max_global = max([max(v) for v in profiles])
contour_levels = np.linspace(0, v_max_global, 100)

for ax, v_prof, title in zip(axes, profiles, titles):
    V_2D = np.tile(mirror(v_prof), (len(z), 1)).T
    contour = ax.contourf(Z, R_grid_2D, V_2D, levels=contour_levels, cmap='viridis')
    
    ax.axhline(R, color='white', linewidth=2, linestyle='--')
    ax.axhline(-R, color='white', linewidth=2, linestyle='--')
    
    ax.set_title(title, fontsize=12, fontweight='bold', pad=10)
    ax.set_ylabel('Radius, r (m)', fontsize=10)
    ax.set_ylim(-R, R)

axes[-1].set_xlabel('Axial Pipe Length, z (m)', fontsize=12)

fig2.subplots_adjust(right=0.85, hspace=0.4)
cbar_ax = fig2.add_axes([0.88, 0.15, 0.02, 0.7]) 
cbar = fig2.colorbar(contour, cax=cbar_ax)
cbar.set_label('Axial Velocity, $v_z$ (m/s)', fontsize=12)

plt.suptitle('Axial Cross-Sectional Flow by Rheology', fontsize=16, y=0.98)

plt.savefig('images/sim_B_axial_heatmaps.png', dpi=300, bbox_inches='tight')
plt.show()
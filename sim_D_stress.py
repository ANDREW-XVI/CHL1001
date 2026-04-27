import numpy as np
import matplotlib.pyplot as plt
import os

if not os.path.exists('images'):
    os.makedirs('images')

# ==========================================
# 1. Physical Parameters 
# ==========================================
R = 0.01            
rho = 1000.0        
dP_dz = 500.0       
epsilon = 1e-8  

# Rheology Functions
def eta_newtonian(gamma_dot): return 0.038  
def eta_powerlaw(gamma_dot): return 0.015 * (gamma_dot**(0.75-1))
def eta_bingham(gamma_dot): return 0.015 + (1.2 / gamma_dot) * (1 - np.exp(-1000 * gamma_dot))

# ==========================================
# 2. Universal Solver Function
# ==========================================
def solve_flow(eta_function, K_p=np.inf, nodes=100):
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
            tau[i] = eta_function(gamma_dot) * dv_dr
            r_half[i] = r[i] + dr/2.0
            
        for i in range(1, nodes-1):
            viscous_term = (r_half[i]*tau[i] - r_half[i-1]*tau[i-1]) / (r[i] * dr)
            gamma_dot_node = abs((v[i+1] - v[i-1]) / (2*dr)) + epsilon
            brinkman_drag = (eta_function(gamma_dot_node) / K_p) if K_p != np.inf else 0
            
            v_new[i] = v[i] + (1/rho) * (dP_dz + viscous_term - brinkman_drag * v[i]) * dt
            
        v_new[0] = v_new[1]  
        v_new[-1] = 0.0      
        if np.max(np.abs(v_new - v)) < 1e-7: break
        v = np.copy(v_new)
        
    gamma_dot_final = np.abs(np.gradient(v, r))
    tau_final = np.array([eta_function(g + epsilon) * g for g in gamma_dot_final])
    dissipation = tau_final * gamma_dot_final
    return r, v, tau_final, dissipation

# ==========================================
# 3. Calculate Data
# ==========================================
print("Calculating open pipe flows...")
r_grid, _, _, diss_newt = solve_flow(eta_newtonian)
_, _, _, diss_power = solve_flow(eta_powerlaw)
_, _, _, diss_bingham = solve_flow(eta_bingham)

K_perms = [np.inf, 1e-3, 5e-5, 5e-6]
labels_K = ['Open Pipe\n($K=\\infty$)', 'High Perm.\n($K=10^{-3}$)', 'Med Perm.\n($K=5\\times10^{-5}$)', 'Low Perm.\n($K=5\\times10^{-6}$)']
wss_values = []

for K in K_perms:
    print(f"Calculating Power-Law flow with K = {K}...")
    _, _, tau_matrix, _ = solve_flow(eta_powerlaw, K_p=K)
    wss_values.append(tau_matrix[-1]) 

# ==========================================
# 4. Visualization 1: Viscous Dissipation (Area Under Curve)
# ==========================================
r_sym = np.concatenate((-r_grid[::-1][:-1], r_grid))
def mirror(arr): return np.concatenate((arr[::-1][:-1], arr))

fig1, ax1 = plt.subplots(figsize=(10, 5))

# Plot lines
ax1.plot(r_sym, mirror(diss_newt), label='Newtonian', color='#1f77b4', linewidth=2)
ax1.plot(r_sym, mirror(diss_power), label='Power-Law', color='#ff7f0e', linewidth=2)
ax1.plot(r_sym, mirror(diss_bingham), label='Bingham Plastic', color='#2ca02c', linewidth=2)

# Shade the area under the curves to represent Total Energy Loss
ax1.fill_between(r_sym, mirror(diss_newt), color='#1f77b4', alpha=0.1)
ax1.fill_between(r_sym, mirror(diss_power), color='#ff7f0e', alpha=0.1)
ax1.fill_between(r_sym, mirror(diss_bingham), color='#2ca02c', alpha=0.2)

ax1.set_title('Internal Viscous Dissipation (Area = Total Energy Lost)', fontsize=14, fontweight='bold', pad=15)
ax1.set_xlabel('Radial Distance, r (m)', fontsize=12)
ax1.set_ylabel('Viscous Dissipation, $\\Phi_v$ (W/m$^3$)', fontsize=12)
ax1.grid(True, linestyle=':', alpha=0.8)
ax1.legend(loc='upper center', framealpha=0.9)
ax1.set_xlim(-R, R)
ax1.set_ylim(0, max(mirror(diss_newt)) * 1.2)

plt.tight_layout()
plt.savefig('images/sim_D_dissipation.png', dpi=300, bbox_inches='tight')

# ==========================================
# 5. Visualization 2: Wall Shear Stress Bar Chart
# ==========================================
fig2, ax2 = plt.subplots(figsize=(10, 5))

bars = ax2.bar(labels_K, wss_values, color=['#7f7f7f', '#1f77b4', '#ff7f0e', '#d62728'], edgecolor='black', width=0.6)

ax2.set_title('Wall Shear Stress (WSS) Attenuation in Porous Media', fontsize=14, fontweight='bold', pad=15)
ax2.set_ylabel('Wall Shear Stress, $\\tau_w$ (Pa)', fontsize=12)
ax2.grid(axis='y', linestyle=':', alpha=0.8)
ax2.set_ylim(0, max(wss_values) * 1.2)

for bar in bars:
    yval = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2, yval + 0.05, f'{yval:.2f} Pa', ha='center', va='bottom', fontweight='bold')

plt.tight_layout()
plt.savefig('images/sim_D_wss.png', dpi=300, bbox_inches='tight')

print("\nSimulation D complete! Saved two separate images.")
plt.show()
from scipy.interpolate import interp1d

# ==========================================
# 5. Cross-Sectional Contour Maps (Simulation A)
# ==========================================
# Select three time steps to visualize (e.g., early, mid, steady-state)
# Assuming v_history has at least 5 saved profiles from the previous code
indices_to_plot = [1, 2, -1] 

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

# Create a high-resolution 2D Cartesian grid
grid_res = 200
x = np.linspace(-R, R, grid_res)
y = np.linspace(-R, R, grid_res)
X, Y = np.meshgrid(x, y)

# Calculate the radial distance of every point on the 2D grid
R_2D = np.sqrt(X**2 + Y**2)

# Find the maximum velocity across all time to keep the color scale consistent
v_max_global = max(v_history[-1])

for idx, ax in zip(indices_to_plot, axes):
    v_prof = v_history[idx]
    t_current = time_stamps[idx]
    
    # Create an interpolation function from the 1D radial data
    interp_func = interp1d(r, v_prof, kind='cubic', bounds_error=False, fill_value=0)
    
    # Map the 1D velocity onto the 2D grid
    V_2D = interp_func(R_2D)
    
    # Mask out the values that fall outside the pipe radius (make them blank)
    V_2D[R_2D > R] = np.nan 
    
    # Plot the contour using the 'magma' colormap for a striking heatmap look
    contour = ax.contourf(X, Y, V_2D, levels=50, cmap='magma', vmin=0, vmax=v_max_global)
    
    # Draw a solid line for the pipe wall
    circle = plt.Circle((0, 0), R, color='black', fill=False, linewidth=2)
    ax.add_patch(circle)
    
    ax.set_title(f't = {t_current:.3f} s', fontsize=14)
    ax.set_aspect('equal') # Ensures the pipe looks perfectly round
    ax.axis('off')         # Hides the X/Y axes for a cleaner visual

# Add a single, unified colorbar at the bottom
cbar_ax = fig.add_axes([0.15, 0.05, 0.7, 0.04]) # [left, bottom, width, height]
cbar = fig.colorbar(contour, cax=cbar_ax, orientation='horizontal')
cbar.set_label('Axial Velocity, $v_z$ (m/s)', fontsize=12)

plt.suptitle('Cross-Sectional Flow Development', fontsize=16, y=1.05)
plt.show()
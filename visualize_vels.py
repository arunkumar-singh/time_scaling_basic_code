import numpy as np
import matplotlib.pyplot as plt

data = np.load("./vel_data/final_vel.npz")

x_vels = data["x_vels"]  
y_vels = data["y_vels"]

print("x_vels shape:", x_vels.shape)
print("y_vels shape:", y_vels.shape)

num_drones = x_vels.shape[0] # 4
num_steps = x_vels.shape[1] # 50
t = np.arange(num_steps)  
plt.figure(figsize=(10, 6))

for i in range(num_drones):
    plt.plot(t, x_vels[i], label=f"Drone {i+1} Vx")
    plt.plot(t, y_vels[i], '--', label=f"Drone {i+1} Vy")

plt.xlabel("Time step")
plt.ylabel("Velocity [m/s]")
plt.title("Stored Velocity Commands")
plt.legend()
plt.grid(True)
plt.show()

import numpy as np
import matplotlib.pyplot as plt

current_max = 84
voltage_ocv = 4.2 * 114

rpm = np.linspace(0,6000, 100)
w = rpm * 2 * np.pi / 60

torque = current_max * voltage_ocv / w
torque = np.minimum(220, torque)

plt.plot(rpm, torque)
plt.xlabel("RPM")
plt.ylabel("torque (Nm)")
plt.title("Max regen torque over RPM")

plt.show()

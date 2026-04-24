import random
import time
import pandas as pd
import matplotlib.pyplot as plt

# ── Constants ──
ACCELERATION_STATES = [-3, -2, -1, 0, 1, 2, 3]
INITIAL_DISTANCE    = 20.0
DESIRED_HEADWAY     = 25.0
HEADWAY_TOLERANCE   = 10.0
MAX_SPEED           = 30.0
LANE_ID             = "road_0"
POSITION_Y          = 0.0

class Truck:
    def __init__(self, vehicle_id, role, initial_pos_x):
        self.vehicle_id     = vehicle_id
        self.role           = role
        self.speed          = 0.0
        self.acceleration   = 0.0
        self.position_x     = initial_pos_x
        self.position_y     = POSITION_Y
        self.system_state   = 0          # 0 = ok, 1 = error
        self.phase          = "normal"
        self.delay_counter  = 0

    def update_state(self):
        if random.random() < 0.1:
            self.system_state = 1 - self.system_state
            self.phase = "error" if self.system_state == 1 else "normal"

    def set_acceleration(self, new_acc):
        self.acceleration = max(min(new_acc, 3.0), -3.0)

    def update_dynamics(self, dt=1.0):
        self.speed += self.acceleration * dt
        self.speed = max(min(self.speed, MAX_SPEED), 0.0)
        self.position_x += self.speed * dt

class Platoon:
    def __init__(self, num_trucks=3, experiment_id=0):
        self.trucks = []
        self.experiment_id = experiment_id
        pos_x = 0.0
        for i in range(num_trucks):
            role = "leader" if i == 0 else f"follower_{i}"
            self.trucks.append(Truck(f"truck_{i}", role, pos_x))
            pos_x -= INITIAL_DISTANCE
        self.time = 0.0
        self.logs = []

    def get_headway(self, truck_index):
        if truck_index == 0:
            return float('inf')
        front_pos = self.trucks[truck_index - 1].position_x
        my_pos = self.trucks[truck_index].position_x
        return front_pos - my_pos

    def update(self, dt=1.0):
        for truck in self.trucks:
            truck.update_state()

        leader = self.trucks[0]
        if random.random() < 0.05:
            new_acc = random.choice([0, 1, 2])
            if new_acc != leader.acceleration:
                leader.set_acceleration(new_acc)
                if new_acc < 0:
                    leader.phase = "braking"

        for i in range(1, len(self.trucks)):
            follower = self.trucks[i]
            if follower.delay_counter > 0:
                follower.delay_counter -= 1
                continue

            headway = self.get_headway(i)
            front_acc = self.trucks[i-1].acceleration

            if follower.system_state == 1:
                if random.choice([True, False]):
                    follower.set_acceleration(front_acc)
                else:
                    follower.set_acceleration(random.choice(ACCELERATION_STATES))
            else:
                new_acc = 0.0
                if headway > DESIRED_HEADWAY + HEADWAY_TOLERANCE:
                    new_acc = 1.5
                elif headway < DESIRED_HEADWAY - HEADWAY_TOLERANCE:
                    new_acc = -1.0 if front_acc <= 0 else 0.0
                if new_acc != follower.acceleration:
                    follower.set_acceleration(new_acc)
                    if new_acc < 0:
                        follower.phase = "braking"

            follower.delay_counter = random.randint(1, 3)

        for truck in self.trucks:
            truck.update_dynamics(dt)

        # ── Log every truck ──
        for i, truck in enumerate(self.trucks):
            self.logs.append({
                "time": self.time,
                "vehicle_id": truck.vehicle_id,
                "role": truck.role,
                "speed": truck.speed,
                "acceleration": truck.acceleration,
                "position_x": truck.position_x,
                "position_y": truck.position_y,
                "headway_distance": self.get_headway(i),
                "lane_id": LANE_ID,
                "system_state": truck.system_state,
                "phase": truck.phase,
                "experiment_id": self.experiment_id
            })

        self.time += dt

    def run_simulation(self, steps=100):
        for _ in range(steps):
            self.update()

    def print_logs_preview(self, max_rows=10):
        if not self.logs:
            print("No logs.")
            return
        df = pd.DataFrame(self.logs)
        print(f"\nPreview of Experiment {self.experiment_id} (first {max_rows} rows):")
        print(df.head(max_rows).to_string(index=False))

# ── Main ──
if __name__ == "__main__":
    for exp_id in range(3):  # ← change to 1, 5, 10... as needed
        print(f"\n{'═'*70}")
        print(f"  Experiment {exp_id}  ")
        print(f"{'═'*70}\n")

        platoon = Platoon(num_trucks=4, experiment_id=exp_id)
        platoon.run_simulation(steps=80)

        # ── 1. Print short preview in console ──
        platoon.print_logs_preview(max_rows=12)

        # ── 2. Save full data to CSV ──
        df = pd.DataFrame(platoon.logs)
        csv_filename = f"experiment_{exp_id}_platoon_trace.csv"
        df.to_csv(csv_filename, index=False, float_format="%.3f")
        print(f"→ Saved full trace:  {csv_filename}")
        print(f"   ({len(df)} rows, {len(df['vehicle_id'].unique())} trucks, {df['time'].max():.1f} seconds)")

        # ── 3. Plotting ──
        plt.close('all')  # Prevent window accumulation
        plt.figure(figsize=(14, 10))
        plt.suptitle(f"Experiment {exp_id} • {len(df)//len(platoon.trucks)} timesteps • {len(platoon.trucks)} trucks", fontsize=16)

        # Speed
        plt.subplot(2, 2, 1)
        for vid in df['vehicle_id'].unique():
            sub = df[df['vehicle_id'] == vid]
            plt.plot(sub['time'], sub['speed'], label=vid)
        plt.title("Speed over Time")
        plt.xlabel("Time (s)")
        plt.ylabel("Speed (m/s)")
        plt.grid(True, alpha=0.3)
        plt.legend()

        # Headway
        plt.subplot(2, 2, 2)
        followers = df[df['role'].str.contains("follower")]
        for vid in followers['vehicle_id'].unique():
            sub = followers[followers['vehicle_id'] == vid]
            plt.plot(sub['time'], sub['headway_distance'], label=vid)
        plt.axhline(15, color='red', ls='--', label='Danger (<15 m)')
        plt.axhline(35, color='orange', ls='--', label='Too far (>35 m)')
        plt.axhline(25, color='green', ls=':', label='Target ~25 m')
        plt.title("Headway Distance over Time")
        plt.xlabel("Time (s)")
        plt.ylabel("Headway (m)")
        plt.grid(True, alpha=0.3)
        plt.legend()

        # Acceleration
        plt.subplot(2, 2, 3)
        for vid in df['vehicle_id'].unique():
            sub = df[df['vehicle_id'] == vid]
            plt.plot(sub['time'], sub['acceleration'], label=vid)
        plt.title("Acceleration over Time")
        plt.xlabel("Time (s)")
        plt.ylabel("Acc (m/s²)")
        plt.grid(True, alpha=0.3)
        plt.legend()

        # Faults
        plt.subplot(2, 2, 4)
        for vid in df['vehicle_id'].unique():
            sub = df[df['vehicle_id'] == vid]
            plt.step(sub['time'], sub['system_state'], label=vid, where='post')
        plt.title("System State (0 = OK, 1 = Fault)")
        plt.xlabel("Time (s)")
        plt.ylabel("State")
        plt.ylim(-0.2, 1.2)
        plt.grid(True, alpha=0.3)
        plt.legend()

        plt.tight_layout(rect=[0, 0, 1, 0.96])
        plt.show()

        time.sleep(0.8)  # small pause between experiments

    print("\nAll experiments finished. CSV files saved in your project folder.")
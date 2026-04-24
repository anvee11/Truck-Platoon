import random
import matplotlib.pyplot as plt
import pandas as pd

# Define constants based on schema and typical truck params
ACCELERATION_STATES = [-3, -2, -1, 0, 1, 2, 3]  # Possible acc values in m/s^2
INITIAL_DISTANCE = 20.0  # Initial gap between trucks in meters
DESIRED_HEADWAY = 25.0  # Target headway distance
HEADWAY_TOLERANCE = 10.0  # Tolerance for adjustment
MAX_SPEED = 30.0  # m/s (~108 km/h)
LANE_ID = "road_0"  # Assume single lane straight road
POSITION_Y = 0.0  # Straight road, no y variation
PHASES = ["normal", "braking", "error"]  # Example phases

class Truck:
    def __init__(self, vehicle_id, role, initial_pos_x):
        self.vehicle_id = vehicle_id
        self.role = role
        self.speed = 0.0  # Initial velocity m/s
        self.acceleration = 0.0  # m/s^2
        self.position_x = initial_pos_x  # meters
        self.position_y = POSITION_Y
        self.system_state = 0  # 0=ok, 1=error
        self.phase = "normal"  # Initial phase
        self.delay_counter = 0  # For reaction delay

    def update_state(self):
        # Randomly flip system state (10% chance)
        if random.random() < 0.1:
            self.system_state = 1 - self.system_state
            self.phase = "error" if self.system_state == 1 else "normal"

    def set_acceleration(self, new_acc):
        self.acceleration = max(min(new_acc, 3.0), -3.0)  # Clamp to realistic range

    def update_dynamics(self, dt=1.0):
        # Update speed and position (simple Euler integration)
        self.speed += self.acceleration * dt
        self.speed = max(min(self.speed, MAX_SPEED), 0.0)  # Clamp speed
        self.position_x += self.speed * dt

class Platoon:
    def __init__(self, num_trucks=3, experiment_id=0):
        self.trucks = []
        self.experiment_id = experiment_id
        pos_x = 0.0
        for i in range(num_trucks):
            role = "leader" if i == 0 else f"follower_{i}"
            self.trucks.append(Truck(f"truck_{i}", role, pos_x))
            pos_x -= INITIAL_DISTANCE  # Followers behind leader
        self.time = 0.0
        self.logs = []  # List of dicts following the schema

    def get_headway(self, truck_index):
        if truck_index == 0:  # Leader has no front
            return float('inf')  # Or large number for no collision risk
        front_pos = self.trucks[truck_index - 1].position_x
        my_pos = self.trucks[truck_index].position_x
        return front_pos - my_pos  # Positive if front is ahead

    def update(self, dt=1.0):
        action_performed = False

        # Update system states for all trucks
        for truck in self.trucks:
            truck.update_state()

        # Leader logic: random acceleration change (5% chance)
        leader = self.trucks[0]
        if random.random() < 0.05:
            new_acc = random.choice([0, 1, 2])
            if new_acc != leader.acceleration:
                leader.set_acceleration(new_acc)
                action_performed = True
                if new_acc < 0:
                    leader.phase = "braking"

        # Follower logic
        for i in range(1, len(self.trucks)):
            follower = self.trucks[i]
            if follower.delay_counter > 0:
                follower.delay_counter -= 1
                continue

            headway = self.get_headway(i)
            front_acc = self.trucks[i-1].acceleration

            if follower.system_state == 1:  # Error: random behavior
                if random.choice([True, False]):
                    follower.set_acceleration(front_acc)  # Mimic front
                else:
                    follower.set_acceleration(random.choice(ACCELERATION_STATES))  # Random
            else:  # Normal: adjust based on headway
                new_acc = 0.0
                if headway > DESIRED_HEADWAY + HEADWAY_TOLERANCE:
                    new_acc = 1.5  # Speed up
                elif headway < DESIRED_HEADWAY - HEADWAY_TOLERANCE:
                    new_acc = -1.0 if front_acc <= 0 else 0.0  # Brake or hold
                if new_acc != follower.acceleration:
                    follower.set_acceleration(new_acc)
                    action_performed = True
                    if new_acc < 0:
                        follower.phase = "braking"

            follower.delay_counter = random.randint(1, 3)  # Random delay

        # Update dynamics for all
        for truck in self.trucks:
            truck.update_dynamics(dt)

        # Log each truck's state at this timestamp
        for i, truck in enumerate(self.trucks):
            log_entry = {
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
            }
            self.logs.append(log_entry)

        self.time += dt
        return action_performed

    def run_simulation(self, steps=100):
        for _ in range(steps):
            self.update()
            # Optional: time.sleep(0.1)  # Slow down for real-time feel

    def print_logs(self):
        # Print as table (simple text format)
        headers = list(self.logs[0].keys())
        print("\t".join(headers))
        for log in self.logs:
            print("\t".join(str(log[h]) for h in headers))

# Run multiple experiments
if __name__ == "__main__":
    for exp_id in range(3):  # Example: 3 experiments
        platoon = Platoon(num_trucks=4, experiment_id=exp_id)  # 4 trucks per platoon
        platoon.run_simulation(steps=50)  # 50 steps per sim
        print(f"\nExecution Trace for Experiment {exp_id}:")
        platoon.print_logs()
        # Optionally save to CSV: import csv; with open(f'exp_{exp_id}.csv', 'w') as f: writer = csv.DictWriter(f, fieldnames=headers); writer.writeheader(); writer.writerows(platoon.logs)
        # for graphs
        df = pd.DataFrame(platoon.logs)
        plt.plot(df[df['role'] == 'leader']['time'], df[df['role'] == 'leader']['speed'], label='Leader')
        plt.legend()
        plt.show()
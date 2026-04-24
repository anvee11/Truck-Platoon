import random
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
from datetime import datetime

# Create results folder
os.makedirs("results", exist_ok=True)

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
        self.system_state   = 0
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
    def __init__(self, num_trucks=4, experiment_id=0, fault_prob=0.10, max_delay=2):
        self.trucks = []
        self.experiment_id = experiment_id
        self.fault_prob = fault_prob
        self.max_delay = max_delay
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
        return self.trucks[truck_index - 1].position_x - self.trucks[truck_index].position_x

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
                follower.set_acceleration(random.choice(ACCELERATION_STATES) if random.random() < 0.5 else front_acc)
            else:
                new_acc = 0.0
                if headway > DESIRED_HEADWAY + HEADWAY_TOLERANCE:
                    new_acc = 1.5
                elif headway < DESIRED_HEADWAY - HEADWAY_TOLERANCE:
                    new_acc = -2.5
                if new_acc != follower.acceleration:
                    follower.set_acceleration(new_acc)
                    if new_acc < 0:
                        follower.phase = "braking"

            follower.delay_counter = random.randint(0, self.max_delay)

        for truck in self.trucks:
            truck.update_dynamics(dt)

        for i, truck in enumerate(self.trucks):
            speed_diff = 0.0 if i == 0 else (self.trucks[i-1].speed - truck.speed)
            self.logs.append({
                "time": self.time,
                "vehicle_id": truck.vehicle_id,
                "role": truck.role,
                "speed": truck.speed,
                "acceleration": truck.acceleration,
                "position_x": truck.position_x,
                "headway_distance": self.get_headway(i),
                "speed_difference": speed_diff,
                "system_state": truck.system_state,
                "phase": truck.phase,
                "experiment_id": self.experiment_id,
                "fault_prob": self.fault_prob,
                "max_delay": self.max_delay
            })

        self.time += dt

    def run_simulation(self, steps=200):
        for _ in range(steps):
            self.update()

    def print_preview(self):
        if not self.logs:
            return
        preview = pd.DataFrame(self.logs).head(10)
        print(f"Preview - Exp {self.experiment_id} (fault={self.fault_prob}, delay={self.max_delay})")
        print(preview.to_string(index=False))

def compute_metrics(df):
    followers = df[df['role'].str.contains("follower")]
    if followers.empty:
        return {}

    min_hw = followers['headway_distance'].min()
    pct_critical = (followers['headway_distance'] < 15).mean() * 100
    harsh_count = (followers['acceleration'] < -3.0).sum()

    return {
        'min_headway': min_hw,
        'pct_critical_time': pct_critical,
        'harsh_brakes': harsh_count,
        'fault_rate': df['system_state'].mean()
    }

# ── MAIN: Run Multiple Phases (this is what was missing) ──
if __name__ == "__main__":
    phases = [
        {"name": "Low_Fault",     "fault_prob": 0.05, "max_delay": 1, "num_trucks": 4},
        {"name": "Medium_Fault",  "fault_prob": 0.10, "max_delay": 2, "num_trucks": 4},
        {"name": "High_Fault",    "fault_prob": 0.20, "max_delay": 3, "num_trucks": 4},
        {"name": "Large_Platoon", "fault_prob": 0.10, "max_delay": 2, "num_trucks": 8},
    ]

    all_results = []

    for phase in phases:
        print(f"\n=== Running Phase: {phase['name']} ===")
        for rep in range(8):  # 8 repetitions per phase
            p = Platoon(
                num_trucks=phase["num_trucks"],
                experiment_id=rep,
                fault_prob=phase["fault_prob"],
                max_delay=phase["max_delay"]
            )
            p.run_simulation(steps=200)
            p.print_preview()

            df = pd.DataFrame(p.logs)
            metrics = compute_metrics(df)
            metrics.update({
                "phase": phase["name"],
                "fault_prob": phase["fault_prob"],
                "max_delay": phase["max_delay"],
                "num_trucks": phase["num_trucks"],
                "repetition": rep
            })
            all_results.append(metrics)

            # Save raw trace
            df.to_csv(f"results/trace_{phase['name']}_rep{rep}.csv", index=False, float_format="%.3f")

    # ── Final Analysis & Drift Detection ──
    summary = pd.DataFrame(all_results)
    summary.to_csv("results/phase_comparison_summary.csv", index=False)

    # Summary table (perfect for your paper)
    print("\n" + "="*80)
    print("PHASE COMPARISON & DRIFT ANALYSIS")
    print("="*80)
    final_table = summary.groupby("phase")[["min_headway", "pct_critical_time", "harsh_brakes"]].agg(["mean", "std"]).round(2)
    print(final_table)

    # Evolution plot (shows drift across phases)
    plt.figure(figsize=(10, 6))
    sns.boxplot(data=summary, x="phase", y="min_headway")
    plt.title("Safety Evolution: Minimum Headway Across Operational Phases")
    plt.ylabel("Minimum Headway (m)")
    plt.xticks(rotation=15)
    plt.grid(True, alpha=0.3)
    plt.savefig("results/drift_min_headway.png", dpi=200, bbox_inches='tight')
    plt.show()

    print("\n✅ All done!")
    print("Check the 'results/' folder for:")
    print("   • phase_comparison_summary.csv")
    print("   • drift_min_headway.png")
    print("   • All raw trace files")
    print("\nYou now have everything required for sections 5.3, 5.4, 5.5 and the paper draft.")

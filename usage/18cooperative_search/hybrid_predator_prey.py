import numpy as np
import yaml
import sys
from ir_sim.env import env_base
from collections import deque
from scipy.ndimage import gaussian_filter

# --- Parameters ---
PREY_ID = 3
PREY_SPEED = 1.0
PREDATOR_SPEED = 0.8
CATCH_RADIUS = 0.5
COMM_RANGE = 5.0
GRID_SIZE = 50  # 50x50 grid for heatmap
WORLD_SIZE = 10.0

class ProbabilityGrid:
    """Heatmap for prey existence probability (SMC-Searcher inspired)"""
    def __init__(self, size=GRID_SIZE, world_size=WORLD_SIZE):
        self.size = size
        self.world_size = world_size
        self.grid = np.ones((size, size)) / (size * size)  # Uniform initially
        self.resolution = world_size / size
        
    def world_to_grid(self, pos):
        """Convert world coordinates to grid indices"""
        x, y = pos
        i = int(np.clip(x / self.resolution, 0, self.size - 1))
        j = int(np.clip(y / self.resolution, 0, self.size - 1))
        return i, j
    
    def grid_to_world(self, i, j):
        """Convert grid indices to world coordinates"""
        x = (i + 0.5) * self.resolution
        y = (j + 0.5) * self.resolution
        return np.array([x, y])
    
    def update_sighting(self, pos):
        """Update when prey is seen"""
        i, j = self.world_to_grid(pos)
        self.grid = np.zeros_like(self.grid)
        self.grid[i, j] = 1.0
        # Spread uncertainty
        self.grid = gaussian_filter(self.grid, sigma=2.0)
        self.grid /= self.grid.sum()
    
    def update_negative(self, pos, radius=1.0):
        """Update when robot sees nothing at position"""
        i, j = self.world_to_grid(pos)
        r = int(radius / self.resolution)
        i_min, i_max = max(0, i-r), min(self.size, i+r+1)
        j_min, j_max = max(0, j-r), min(self.size, j+r+1)
        self.grid[i_min:i_max, j_min:j_max] *= 0.1  # Reduce probability
        self.grid /= self.grid.sum()
    
    def decay(self, rate=0.95):
        """Decay old information over time"""
        self.grid = self.grid * rate + (1 - rate) / (self.size * self.size)
        self.grid /= self.grid.sum()
    
    def get_high_prob_zones(self, n=3):
        """Get top N high probability zones"""
        flat_idx = np.argsort(self.grid.flatten())[-n:]
        zones = []
        for idx in flat_idx:
            i, j = np.unravel_index(idx, self.grid.shape)
            zones.append(self.grid_to_world(i, j))
        return zones

class Arbitrator:
    """Decides between Rule-Based and AI-Based control"""
    def __init__(self):
        self.mode = 'RULE_BASED'
        self.time_since_seen = 0
        
    def decide(self, prey_visible, time_since_seen):
        """
        Decision Logic:
        - If prey visible: RULE_BASED (fast intercept)
        - If prey lost < 5 sec: RULE_BASED (use last known position)
        - If prey lost > 5 sec: AI_BASED (probabilistic search)
        """
        if prey_visible:
            self.mode = 'RULE_BASED'
            self.time_since_seen = 0
        else:
            self.time_since_seen = time_since_seen
            if time_since_seen > 5.0:
                self.mode = 'AI_BASED'
            else:
                self.mode = 'RULE_BASED'
        return self.mode

class Prey:
    def __init__(self, robot_id, state):
        self.id = robot_id
        self.state = state
        self.max_speed = PREY_SPEED
    
    def update_state(self, state):
        self.state = state

    def plan(self, predators_states, obstacles=[]):
        """Potential Field Evasion"""
        force = np.zeros(2)
        
        # Repulsion from Predators
        for p_state in predators_states:
            diff = self.state[:2] - p_state[:2]
            dist = np.linalg.norm(diff)
            if dist < 4.0:
                force += (diff / (dist**2 + 0.1)) * 2.0
        
        # Wall repulsion
        x, y = self.state[0], self.state[1]
        force += np.array([1.0/(x+0.1)**2, 0]) if x < 2 else np.zeros(2)
        force += np.array([-1.0/(10-x+0.1)**2, 0]) if x > 8 else np.zeros(2)
        force += np.array([0, 1.0/(y+0.1)**2]) if y < 2 else np.zeros(2)
        force += np.array([0, -1.0/(10-y+0.1)**2]) if y > 8 else np.zeros(2)

        # Random noise
        force += np.random.randn(2) * 0.5

        if np.linalg.norm(force) > 0:
            direction = force / np.linalg.norm(force)
            vel = direction * self.max_speed
        else:
            vel = np.zeros(2)
            
        return vel

class HybridPredator:
    def __init__(self, robot_id, state, heatmap):
        self.id = robot_id
        self.state = state
        self.max_speed = PREDATOR_SPEED
        self.role = 'SEARCH'
        self.prey_belief = None
        self.kf_history = deque(maxlen=5)
        self.heatmap = heatmap  # Shared reference
        self.assigned_zone = None
        
    def update_state(self, state):
        self.state = state

    def estimate_prey(self, prey_state):
        """Kalman Filter / Prediction"""
        if prey_state is not None:
             self.prey_belief = prey_state
             self.kf_history.append(prey_state)
             
    def predict_intercept(self, time_horizon=3.0):
        """Linear prediction for interception"""
        if self.prey_belief is None:
            return None
        
        if len(self.kf_history) >= 2:
            prev = self.kf_history[-2]
            curr = self.kf_history[-1]
            vel = (curr[:2] - prev[:2]) / 0.1
            pred_pos = curr[:2] + vel * time_horizon
            pred_pos = np.clip(pred_pos, 0, 10)
            return pred_pos
        else:
            return self.prey_belief[:2]

    def plan_rule_based(self, role, prey_pos):
        """Rule-Based Controller: Intercept + Formation"""
        if role == 'CHASER':
            intercept = self.predict_intercept()
            if intercept is None: 
                force = prey_pos - self.state[:2]
            else: 
                force = intercept - self.state[:2]

        elif role == 'BLOCKER':
            angle_offset = (self.id * 1.5)
            offset = np.array([np.cos(angle_offset), np.sin(angle_offset)]) * 2.0
            target = prey_pos + offset
            force = target - self.state[:2]
        else:
            force = np.zeros(2)

        if np.linalg.norm(force) > 0:
            direction = force / np.linalg.norm(force)
            vel = direction * self.max_speed
        else:
            vel = np.zeros(2)
            
        return vel
    
    def plan_ai_based(self, team_positions):
        """AI-Based Controller: Probabilistic Search"""
        # Get high probability zones
        zones = self.heatmap.get_high_prob_zones(n=len(team_positions))
        
        # Assign zones to minimize overlap (simple greedy)
        if self.assigned_zone is None or np.random.rand() < 0.1:
            # Reassign occasionally
            available_zones = zones.copy()
            for other_pos in team_positions:
                if np.array_equal(other_pos, self.state[:2]):
                    continue
                # Remove zones too close to other robots
                available_zones = [z for z in available_zones 
                                   if np.linalg.norm(z - other_pos) > 2.0]
            
            if available_zones:
                # Pick closest available zone
                dists = [np.linalg.norm(z - self.state[:2]) for z in available_zones]
                self.assigned_zone = available_zones[np.argmin(dists)]
            else:
                self.assigned_zone = zones[self.id % len(zones)]
        
        # Move to assigned zone
        force = self.assigned_zone - self.state[:2]
        
        if np.linalg.norm(force) > 0:
            direction = force / np.linalg.norm(force)
            vel = direction * self.max_speed
        else:
            vel = np.random.randn(2) * 0.3  # Random walk
            
        return vel

def run_hybrid_simulation():
    world_name = 'predator_prey_world.yaml'
    env = env_base(world_name=world_name, plot=True, init_mode=0)
    
    robots = env.components['robots'].robot_list
    prey_robot = robots[PREY_ID]
    predators_robots = [r for i, r in enumerate(robots) if i != PREY_ID]
    
    # Initialize Components
    heatmap = ProbabilityGrid()
    arbitrator = Arbitrator()
    prey_agent = Prey(PREY_ID, prey_robot.state)
    predator_agents = [HybridPredator(r.id, r.state, heatmap) for r in predators_robots]

    print("🎯 Hybrid Predator-Prey System Started")
    print(f"Prey ID: {PREY_ID}, Predators: {[p.id for p in predator_agents]}")
    
    prey_visible = True
    last_seen_pos = prey_robot.state[:2]
    time_since_seen = 0.0

    for step in range(1000):
        # Update States
        prey_agent.update_state(prey_robot.state)
        predators_states = [p.state for p in predators_robots]
        
        for j, agent in enumerate(predator_agents):
            agent.update_state(predators_robots[j].state)

        # 1. Prey Plan
        prey_vel_vec = prey_agent.plan(predators_states)
        
        # 2. Perception: Check if prey is visible (simplified: always visible for now)
        # In real scenario, check lidar range
        prey_visible = True  # TODO: Add occlusion logic
        prey_pos = prey_agent.state[:2]
        
        if prey_visible:
            last_seen_pos = prey_pos
            time_since_seen = 0.0
            heatmap.update_sighting(prey_pos)
        else:
            time_since_seen += 0.1
            heatmap.decay()
            for agent in predator_agents:
                heatmap.update_negative(agent.state[:2], radius=1.0)
        
        # 3. Arbitrator Decision
        mode = arbitrator.decide(prey_visible, time_since_seen)
        
        # 4. Role Assignment (for Rule-Based mode)
        dists = [np.linalg.norm(p.state[:2] - last_seen_pos) for p in predator_agents]
        chaser_idx = np.argmin(dists)
        
        # 5. Planning
        vel_list = []
        idx = 0
        
        for j, robot in enumerate(robots):
            if robot.id == PREY_ID:
                vel_list.append(np.expand_dims(prey_vel_vec, axis=1))
            else:
                agent = predator_agents[idx]
                agent.estimate_prey(prey_robot.state)
                
                if mode == 'RULE_BASED':
                    role = 'CHASER' if idx == chaser_idx else 'BLOCKER'
                    p_vel_vec = agent.plan_rule_based(role, last_seen_pos)
                else:  # AI_BASED
                    team_pos = [a.state[:2] for a in predator_agents]
                    p_vel_vec = agent.plan_ai_based(team_pos)
                
                vel_list.append(np.expand_dims(p_vel_vec, axis=1))
                idx += 1

        # 6. Step & Render
        env.robot_step(vel_list)
        env.render()
        
        # Display mode
        if step % 10 == 0:
            print(f"Step {step}: Mode={mode}, Time since seen={time_since_seen:.1f}s")
        
        # 7. Catch Check
        for p in predator_agents:
            if np.linalg.norm(p.state[:2] - prey_agent.state[:2]) < CATCH_RADIUS:
                print(f"✅ Caught by Predator {p.id} at step {step}!")
                print(f"Final Mode: {mode}")
                env.show()
                return

    print("⏱️ Simulation ended without capture")
    env.show()

if __name__ == '__main__':
    run_hybrid_simulation()

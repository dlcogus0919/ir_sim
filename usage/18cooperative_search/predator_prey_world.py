import numpy as np
import yaml
import sys
from ir_sim.env import env_base
from collections import deque

# --- Parameters ---
PREY_ID = 3  # The last robot is the prey
PREY_SPEED = 1.0
PREDATOR_SPEED = 0.8
CATCH_RADIUS = 0.5
COMM_RANGE = 5.0

class Prey:
    def __init__(self, robot_id, state):
        self.id = robot_id
        self.state = state
        self.max_speed = PREY_SPEED
    
    def update_state(self, state):
        self.state = state

    def plan(self, predators_states, obstacles=[]):
        """
        Potential Field Evasion:
        - Repulsion from Predators
        - Repulsion from Obstacles / Walls
        - Slight random walk
        """
        force = np.zeros(2)
        
        # 1. Repulsion from Predators
        for p_state in predators_states:
            diff = self.state[:2] - p_state[:2]
            dist = np.linalg.norm(diff)
            if dist < 4.0: # Sensing range
                force += (diff / (dist**2 + 0.1)) * 2.0
        
        # 2. Repulsion from Walls (0,0 to 10,10)
        x, y = self.state[0], self.state[1]
        force += np.array([1.0/(x+0.1)**2, 0])      if x < 2 else np.zeros(2)
        force += np.array([-1.0/(10-x+0.1)**2, 0]) if x > 8 else np.zeros(2)
        force += np.array([0, 1.0/(y+0.1)**2])      if y < 2 else np.zeros(2)
        force += np.array([0, -1.0/(10-y+0.1)**2]) if y > 8 else np.zeros(2)

        # 3. Random noise
        force += np.random.randn(2) * 0.5

        # Normalize and set speed
        if np.linalg.norm(force) > 0:
            direction = force / np.linalg.norm(force)
            vel = direction * self.max_speed
        else:
            vel = np.zeros(2)
            
        return vel

class Predator:
    def __init__(self, robot_id, state):
        self.id = robot_id
        self.state = state
        self.max_speed = PREDATOR_SPEED
        self.role = 'SEARCH' # SEARCH, CHASE, BLOCK
        self.target_pos = None
        self.prey_belief = None # (x, y, vx, vy)
        self.kf_history = deque(maxlen=5)

    def update_state(self, state):
        self.state = state

    def communicate(self, other_predators):
        """
        Share prey belief and negotiate roles.
        """
        # Simplified: If anyone sees the prey, everyone knows.
        pass 

    def estimate_prey(self, prey_state):
        """
        Update Kalman Filter / Prediction
        """
        if prey_state is not None:
             self.prey_belief = prey_state
             self.kf_history.append(prey_state)
             
    def predict_intercept(self, time_horizon=3.0):
        if self.prey_belief is None:
            return None
        
        # Simple linear prediction
        if len(self.kf_history) >= 2:
            prev = self.kf_history[-2]
            curr = self.kf_history[-1]
            vel = (curr[:2] - prev[:2]) / 0.1 # assuming 0.1 step
            pred_pos = curr[:2] + vel * time_horizon
            
            # Clamp to world
            pred_pos = np.clip(pred_pos, 0, 10)
            return pred_pos
        else:
            return self.prey_belief[:2]

    def plan(self, role, prey_pos):
        if prey_pos is None:
             # Search (Random walk or patrol)
             return np.random.randn(2) * 0.5
        
        if role == 'CHASER':
            # Go directly to Intercept Point
            intercept = self.predict_intercept()
            if intercept is None: force = prey_pos - self.state[:2]
            else: force = intercept - self.state[:2]

        elif role == 'BLOCKER':
            # Position at +45 or -45 degrees relative to Prey Velocity
            # For simplicity, let's just surround: Target = Prey + Offset
            # Offset based on ID
            angle_offset = (self.id * 1.5) # simple spread
            offset = np.array([np.cos(angle_offset), np.sin(angle_offset)]) * 2.0
            target = prey_pos + offset
            force = target - self.state[:2]
            
        else:
            force = np.zeros(2)

        # Basic movement
        if np.linalg.norm(force) > 0:
            direction = force / np.linalg.norm(force)
            vel = direction * self.max_speed
        else:
            vel = np.zeros(2)
            
        return vel

def run_simulation():
    world_name = 'predator_prey_world.yaml'
    env = env_base(world_name=world_name, plot=True, init_mode=0)
    
    robots = env.components['robots'].robot_list
    prey_robot = robots[PREY_ID]
    predators_robots = [r for i, r in enumerate(robots) if i != PREY_ID]
    
    # Initialize Agents
    prey_agent = Prey(PREY_ID, prey_robot.state)
    predator_agents = [Predator(r.id, r.state) for r in predators_robots]

    print("Target (Prey) ID:", PREY_ID)
    print("Predators IDs:", [p.id for p in predator_agents])

    for i in range(1000):
        # Update States
        prey_agent.update_state(prey_robot.state)
        predators_states = []
        for j, agent in enumerate(predator_agents):
            agent.update_state(predators_robots[j].state)
            predators_states.append(agent.state)

        # 1. Prey Plan
        prey_vel_vec = prey_agent.plan(predators_states)
        
        # 2. Predator Perception & Communication
        # Assume perfect comms for now for testing
        prey_pos = prey_agent.state[:2]
        
        # 3. Predator Role Assignment (Auction / Distance)
        dists = [np.linalg.norm(p.state[:2] - prey_pos) for p in predator_agents]
        chaser_idx = np.argmin(dists)
        
        vel_list = []
        # Update and Plan for Predators
        idx = 0
        for j, robot in enumerate(robots):
            if robot.id == PREY_ID:
                # Set Prey Velocity
                robot.goal = np.expand_dims(np.array([prey_robot.state[0]+prey_vel_vec[0], prey_robot.state[1]+prey_vel_vec[1], 0]), axis=1)
                vel = np.expand_dims(prey_vel_vec, axis=1) # simplified direct velocity control
                vel_list.append(vel)
            else:
                agent = predator_agents[idx]
                agent.estimate_prey(prey_robot.state) # Perfect sensing
                
                role = 'CHASER' if idx == chaser_idx else 'BLOCKER'
                p_vel_vec = agent.plan(role, prey_pos)
                
                # Convert to robot control (simple P controller or direct)
                # robot.goal = np.expand_dims(np.array([agent.state[0]+p_vel_vec[0], agent.state[1]+p_vel_vec[1], 0]), axis=1)
                # vel = robot.cal_des_vel()
                vel_list.append(np.expand_dims(p_vel_vec, axis=1))
                idx += 1

        # Step
        env.robot_step(vel_list)
        env.render()
        
        # Catch logic
        for p in predator_agents:
            if np.linalg.norm(p.state[:2] - prey_agent.state[:2]) < CATCH_RADIUS:
                print(f"Caught by Predator {p.id} at step {i}!")
                return 

    env.show()

if __name__ == '__main__':
    run_simulation()

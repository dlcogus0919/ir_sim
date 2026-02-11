import numpy as np
from ir_sim.env import env_base
from ir_sim.world import mobile_robot 
import yaml
import sys
from pathlib import Path

# Custom Robot Class with Local Knowledge and Consensus
class CooperativeRobot:
    def __init__(self, robot_id, state, initial_targets):
        self.id = robot_id
        self.state = state
        self.local_visited = set()  # L: Locally visited points
        self.global_visited = set() # G: Globally known visited points
        self.all_targets = initial_targets # All possible targets
        self.current_target = None
        self.communication_range = 2.0 # Threshold for communication

    def update_state(self, state):
        self.state = state

    def check_visit(self):
        # Check if robot is close enough to any unvisited target
        visit_radius = 0.5
        for i, target in enumerate(self.all_targets):
             if i not in self.global_visited:
                dist = np.linalg.norm(self.state[:2] - np.array(target))
                if dist < visit_radius:
                    self.local_visited.add(i)
                    self.global_visited.add(i)
                    print(f"Robot {self.id} visited target {i} at {target}")

    def communicate(self, other_robot):
        # Consensus: Union of visited sets
        dist = np.linalg.norm(self.state[:2] - other_robot.state[:2])
        if dist < self.communication_range:
            # Exchange knowledge
            new_global = self.global_visited | other_robot.global_visited | self.local_visited | other_robot.local_visited
            self.global_visited = new_global
            other_robot.global_visited = new_global
            return True
        return False

    def plan(self):
        # Simple Greedy Strategy: Go to nearest unvisited target
        unvisited_indices = [i for i in range(len(self.all_targets)) if i not in self.global_visited]
        
        if not unvisited_indices:
            return np.zeros(2) # Stop if all visited

        # Find nearest
        min_dist = float('inf')
        nearest_target = None
        
        for idx in unvisited_indices:
            target_pos = np.array(self.all_targets[idx])
            dist = np.linalg.norm(self.state[:2] - target_pos)
            if dist < min_dist:
                min_dist = dist
                nearest_target = target_pos
        
        self.current_target = nearest_target
        
        # Simple P-controller for differential drive (simplified)
        # This part needs to interface with mobile_robot specific logic ideally
        # returning desired velocity directly for now
        
        # Calculate desired velocity vector
        diff = nearest_target - self.state[:2]
        desired_angle = np.arctan2(diff[1], diff[0])
        
        # Determine linear and angular velocity
        # Ideally we use the robot object's internal kinematics helper but let's do a simple one
        # V = k * dist, W = k * angle_diff
        
        return nearest_target # We return target point for nav, or velocity? 
        # env_base.robot.cal_des_vel() usually calculates velocity based on internal goal
        # We need to set the robot's goal in the simulation environment or calculate velocity manually.

def run_cooperative_search():
    # Load World
    world_name = 'cooperative_search_world.yaml'
    env = env_base(world_name=world_name, plot=True, init_mode=0)
    
    # helper to load custom targets from yaml since env_base might not parse 'targets'
    with open(world_name) as file:
        yaml_data = yaml.load(file, Loader=yaml.FullLoader)
        targets = yaml_data.get('targets', {}).get('state_list', [])

    # Initialize Custom Robot Agents (Logic layer)
    agents = []
    for i, robot in enumerate(env.components['robots'].robot_list):
        agent = CooperativeRobot(i, robot.state, targets)
        agents.append(agent)

    print(f"Simulation Start. Targets: {targets}")

    for i in range(500):
        
        # 1. Update State & Visualization
        vel_list = []
        for j, agent in enumerate(agents):
            robot = env.components['robots'].robot_list[j]
            agent.update_state(robot.state)
            agent.check_visit()
            
            # Draw targets
            if env.plot:
                for t_idx, target in enumerate(targets):
                    color = 'g' if t_idx in agent.global_visited else 'r'
                    # Note: This draws for each robot, might flicker. Better to draw once globally.
                    #env.world_plot.ax.plot(target[0], target[1], color + 'o') 
                    pass

        # 2. Communication Phase
        if len(agents) > 1:
            agents[0].communicate(agents[1]) # Simplification for 2 robots
            
        # 3. Planning Phase
        for j, agent in enumerate(agents):
            robot = env.components['robots'].robot_list[j]
            target_pos = agent.plan()
            
            if isinstance(target_pos, np.ndarray):
                # Using ir_sim's calculate velocity to point function if available, 
                # otherwise standard navigation
                # env.robot is a list or single object? env.components['robots'] is the manager
                
                # Directly calculate velocity to target using robot's internal method if possible
                # mobile_robot has `cal_des_vel` but usually uses `self.goal`
                
                robot.goal = np.expand_dims(np.array([target_pos[0], target_pos[1], 0]), axis=1)
                vel = robot.cal_des_vel() 
                vel_list.append(vel)
            else:
                vel_list.append(np.zeros((2, 1)))

        # 4. Step & Render
        env.robot_step(vel_list)
        env.render()
        
        # Custom Plotting for Targets
        if env.plot:
             for t_idx, target in enumerate(targets):
                # Check if ANY robot knows it's visited (using Global knowledge of Robot 0 as ground truth for display)
                is_visited = t_idx in agents[0].global_visited 
                color = 'green' if is_visited else 'red'
                env.world_plot.ax.plot(target[0], target[1], marker='x', color=color, markersize=10)
        
        if len(agents[0].global_visited) == len(targets):
            print(f"All targets visited at step {i}!")
            break

    env.show()

if __name__ == '__main__':
    run_cooperative_search()

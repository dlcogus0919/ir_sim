import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
import random
from ir_sim.env import env_base

# --- RL Parameters ---
PREY_ID = 3
PREY_SPEED = 1.0
PREDATOR_SPEED = 0.8
CATCH_RADIUS = 0.5
GAMMA = 0.99  # Discount factor
LR = 0.001
BATCH_SIZE = 64
MEMORY_SIZE = 10000
EPSILON_START = 1.0
EPSILON_END = 0.01
EPSILON_DECAY = 0.995

class ResidualPolicyNetwork(nn.Module):
    """
    Neural Network that learns RESIDUAL actions on top of rule-based policy.
    Input: State (robot pos, prey pos, team positions)
    Output: Residual velocity adjustment (dx, dy)
    """
    def __init__(self, state_dim=10, action_dim=2):
        super(ResidualPolicyNetwork, self).__init__()
        self.fc1 = nn.Linear(state_dim, 128)
        self.fc2 = nn.Linear(128, 128)
        self.fc3 = nn.Linear(128, 64)
        self.fc4 = nn.Linear(64, action_dim)
        
    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = torch.relu(self.fc3(x))
        x = torch.tanh(self.fc4(x))  # Output in [-1, 1]
        return x

class ReplayBuffer:
    """Experience Replay Buffer for stable training"""
    def __init__(self, capacity=MEMORY_SIZE):
        self.buffer = deque(maxlen=capacity)
    
    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))
    
    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (np.array(states), np.array(actions), np.array(rewards), 
                np.array(next_states), np.array(dones))
    
    def __len__(self):
        return len(self.buffer)

class Prey:
    def __init__(self, robot_id, state):
        self.id = robot_id
        self.state = state
        self.max_speed = PREY_SPEED
    
    def update_state(self, state):
        self.state = state

    def plan(self, predators_states):
        """Potential Field Evasion"""
        force = np.zeros(2)
        
        for p_state in predators_states:
            diff = self.state[:2] - p_state[:2]
            dist = np.linalg.norm(diff)
            if dist < 4.0:
                force += (diff / (dist**2 + 0.1)) * 2.0
        
        x, y = self.state[0], self.state[1]
        force += np.array([1.0/(x+0.1)**2, 0]) if x < 2 else np.zeros(2)
        force += np.array([-1.0/(10-x+0.1)**2, 0]) if x > 8 else np.zeros(2)
        force += np.array([0, 1.0/(y+0.1)**2]) if y < 2 else np.zeros(2)
        force += np.array([0, -1.0/(10-y+0.1)**2]) if y > 8 else np.zeros(2)
        force += np.random.randn(2) * 0.5

        if np.linalg.norm(force) > 0:
            direction = force / np.linalg.norm(force)
            vel = direction * self.max_speed
        else:
            vel = np.zeros(2)
        return vel

class RLPredator:
    def __init__(self, robot_id, state, policy_net):
        self.id = robot_id
        self.state = state
        self.max_speed = PREDATOR_SPEED
        self.policy_net = policy_net
        self.kf_history = deque(maxlen=5)
        self.prey_belief = None
        
    def update_state(self, state):
        self.state = state
    
    def estimate_prey(self, prey_state):
        if prey_state is not None:
            self.prey_belief = prey_state
            self.kf_history.append(prey_state)
    
    def predict_intercept(self, time_horizon=3.0):
        """Rule-Based Prediction"""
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
    
    def get_state_vector(self, prey_pos, team_positions):
        """Convert environment to NN input"""
        # State: [my_x, my_y, prey_x, prey_y, dist_to_prey, 
        #         teammate1_x, teammate1_y, teammate2_x, teammate2_y, my_id]
        state = []
        state.extend(self.state[:2])  # My position
        state.extend(prey_pos)  # Prey position
        dist = np.linalg.norm(self.state[:2] - prey_pos)
        state.append(dist)  # Distance to prey
        
        # Add up to 2 teammates (pad if fewer)
        for i, pos in enumerate(team_positions[:2]):
            if not np.array_equal(pos, self.state[:2]):
                state.extend(pos)
        while len(state) < 9:
            state.extend([0, 0])
        
        state.append(self.id / 10.0)  # Normalized ID
        return np.array(state, dtype=np.float32)
    
    def rule_based_action(self, prey_pos):
        """Base Rule-Based Policy"""
        intercept = self.predict_intercept()
        if intercept is None:
            target = prey_pos
        else:
            target = intercept
        
        force = target - self.state[:2]
        if np.linalg.norm(force) > 0:
            direction = force / np.linalg.norm(force)
            vel = direction * self.max_speed
        else:
            vel = np.zeros(2)
        return vel
    
    def act(self, prey_pos, team_positions, epsilon=0.0):
        """Hybrid Action: Rule-Based + RL Residual"""
        # 1. Rule-Based baseline
        base_action = self.rule_based_action(prey_pos)
        
        # 2. RL Residual (with epsilon-greedy)
        if random.random() < epsilon:
            residual = np.random.randn(2) * 0.5
        else:
            state_vec = self.get_state_vector(prey_pos, team_positions)
            with torch.no_grad():
                state_tensor = torch.FloatTensor(state_vec).unsqueeze(0)
                residual_tensor = self.policy_net(state_tensor)
                residual = residual_tensor.squeeze(0).numpy() * 0.3  # Scale residual
        
        # 3. Combine
        final_action = base_action + residual
        
        # Clip to max speed
        if np.linalg.norm(final_action) > self.max_speed:
            final_action = final_action / np.linalg.norm(final_action) * self.max_speed
        
        return final_action, base_action, residual

def compute_reward(predators, prey, caught, prev_distances):
    """
    Reward Shaping:
    - Large reward for catching prey
    - Small reward for getting closer
    - Penalty for time
    - Bonus for team spread
    """
    reward = -0.1  # Time penalty
    
    if caught:
        return 100.0
    
    # Distance reward
    distances = [np.linalg.norm(p.state[:2] - prey.state[:2]) for p in predators]
    min_dist = min(distances)
    
    if prev_distances is not None:
        prev_min_dist = min(prev_distances)
        if min_dist < prev_min_dist:
            reward += (prev_min_dist - min_dist) * 5.0  # Closer is better
    
    # Team spread bonus (avoid clustering)
    if len(predators) > 1:
        spread = 0
        for i, p1 in enumerate(predators):
            for p2 in predators[i+1:]:
                spread += np.linalg.norm(p1.state[:2] - p2.state[:2])
        spread /= (len(predators) * (len(predators) - 1) / 2)
        reward += spread * 0.1
    
    return reward

def train_episode(env, predators, prey_agent, policy_net, replay_buffer, epsilon):
    """Run one training episode"""
    robots = env.components['robots'].robot_list
    prey_robot = robots[PREY_ID]
    predators_robots = [r for i, r in enumerate(robots) if i != PREY_ID]
    
    prey_agent.update_state(prey_robot.state)
    for j, agent in enumerate(predators):
        agent.update_state(predators_robots[j].state)
    
    total_reward = 0
    prev_distances = None
    
    for step in range(200):  # Max 200 steps per episode
        # Get states
        predators_states = [p.state for p in predators_robots]
        prey_pos = prey_robot.state[:2]
        team_positions = [p.state[:2] for p in predators]
        
        # Prey action
        prey_vel = prey_agent.plan(predators_states)
        
        # Predators actions
        vel_list = []
        states = []
        actions = []
        
        idx = 0
        for j, robot in enumerate(robots):
            if robot.id == PREY_ID:
                vel_list.append(np.expand_dims(prey_vel, axis=1))
            else:
                agent = predators[idx]
                agent.estimate_prey(prey_robot.state)
                
                state_vec = agent.get_state_vector(prey_pos, team_positions)
                action, base, residual = agent.act(prey_pos, team_positions, epsilon)
                
                states.append(state_vec)
                actions.append(residual)  # Store residual for learning
                
                vel_list.append(np.expand_dims(action, axis=1))
                idx += 1
        
        # Step environment
        env.robot_step(vel_list)
        
        # Check if caught
        caught = False
        for p in predators:
            if np.linalg.norm(p.state[:2] - prey_agent.state[:2]) < CATCH_RADIUS:
                caught = True
                break
        
        # Compute reward
        distances = [np.linalg.norm(p.state[:2] - prey_agent.state[:2]) for p in predators]
        reward = compute_reward(predators, prey_agent, caught, prev_distances)
        prev_distances = distances
        total_reward += reward
        
        # Get next states
        next_prey_pos = prey_robot.state[:2]
        next_team_positions = [p.state[:2] for p in predators]
        next_states = [p.get_state_vector(next_prey_pos, next_team_positions) for p in predators]
        
        # Store transitions
        for i in range(len(predators)):
            replay_buffer.push(states[i], actions[i], reward, next_states[i], caught)
        
        if caught:
            break
    
    return total_reward, step + 1

def train_rl_agent(num_episodes=1000):
    """Main training loop"""
    print("🚀 Starting Hybrid RL Training...")
    
    # Initialize
    policy_net = ResidualPolicyNetwork()
    target_net = ResidualPolicyNetwork()
    target_net.load_state_dict(policy_net.state_dict())
    
    optimizer = optim.Adam(policy_net.parameters(), lr=LR)
    replay_buffer = ReplayBuffer()
    
    epsilon = EPSILON_START
    
    rewards_history = []
    
    for episode in range(num_episodes):
        # Create environment
        world_name = 'predator_prey_world.yaml'
        env = env_base(world_name=world_name, plot=False, init_mode=0)
        
        robots = env.components['robots'].robot_list
        prey_robot = robots[PREY_ID]
        predators_robots = [r for i, r in enumerate(robots) if i != PREY_ID]
        
        prey_agent = Prey(PREY_ID, prey_robot.state)
        predators = [RLPredator(r.id, r.state, policy_net) for r in predators_robots]
        
        # Run episode
        total_reward, steps = train_episode(env, predators, prey_agent, policy_net, 
                                           replay_buffer, epsilon)
        rewards_history.append(total_reward)
        
        # Train network
        if len(replay_buffer) > BATCH_SIZE:
            states, actions, rewards, next_states, dones = replay_buffer.sample(BATCH_SIZE)
            
            states_t = torch.FloatTensor(states)
            actions_t = torch.FloatTensor(actions)
            rewards_t = torch.FloatTensor(rewards)
            next_states_t = torch.FloatTensor(next_states)
            dones_t = torch.FloatTensor(dones)
            
            # Q-learning update (simplified)
            predicted_residuals = policy_net(states_t)
            loss = nn.MSELoss()(predicted_residuals, actions_t)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        
        # Decay epsilon
        epsilon = max(EPSILON_END, epsilon * EPSILON_DECAY)
        
        # Update target network
        if episode % 10 == 0:
            target_net.load_state_dict(policy_net.state_dict())
        
        # Logging
        if episode % 50 == 0:
            avg_reward = np.mean(rewards_history[-50:]) if len(rewards_history) >= 50 else np.mean(rewards_history)
            print(f"Episode {episode}/{num_episodes} | Avg Reward: {avg_reward:.2f} | Epsilon: {epsilon:.3f}")
    
    # Save model
    torch.save(policy_net.state_dict(), 'rl_predator_policy.pth')
    print("✅ Training complete! Model saved to 'rl_predator_policy.pth'")
    
    return policy_net

if __name__ == '__main__':
    trained_policy = train_rl_agent(num_episodes=500)

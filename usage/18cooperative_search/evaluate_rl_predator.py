import numpy as np
import torch
from ir_sim.env import env_base
from train_rl_predator import ResidualPolicyNetwork, RLPredator, Prey, PREY_ID

def evaluate_rl_agent(model_path='rl_predator_policy.pth', num_episodes=10, visualize=True):
    """
    Evaluate trained RL agent
    """
    print("🎮 Evaluating Trained RL Agent...")
    
    # Load trained policy
    policy_net = ResidualPolicyNetwork()
    policy_net.load_state_dict(torch.load(model_path))
    policy_net.eval()
    
    success_count = 0
    total_steps = []
    
    for episode in range(num_episodes):
        world_name = 'predator_prey_world.yaml'
        env = env_base(world_name=world_name, plot=visualize, init_mode=0)
        
        robots = env.components['robots'].robot_list
        prey_robot = robots[PREY_ID]
        predators_robots = [r for i, r in enumerate(robots) if i != PREY_ID]
        
        prey_agent = Prey(PREY_ID, prey_robot.state)
        predators = [RLPredator(r.id, r.state, policy_net) for r in predators_robots]
        
        print(f"\n📍 Episode {episode + 1}/{num_episodes}")
        
        for step in range(500):
            # Update states
            prey_agent.update_state(prey_robot.state)
            predators_states = [p.state for p in predators_robots]
            
            for j, agent in enumerate(predators):
                agent.update_state(predators_robots[j].state)
            
            # Prey action
            prey_vel = prey_agent.plan(predators_states)
            
            # Predators actions (no exploration, epsilon=0)
            vel_list = []
            prey_pos = prey_robot.state[:2]
            team_positions = [p.state[:2] for p in predators]
            
            idx = 0
            for j, robot in enumerate(robots):
                if robot.id == PREY_ID:
                    vel_list.append(np.expand_dims(prey_vel, axis=1))
                else:
                    agent = predators[idx]
                    agent.estimate_prey(prey_robot.state)
                    action, base, residual = agent.act(prey_pos, team_positions, epsilon=0.0)
                    vel_list.append(np.expand_dims(action, axis=1))
                    idx += 1
            
            # Step
            env.robot_step(vel_list)
            if visualize:
                env.render(time=0.01)
            
            # Check catch
            caught = False
            for p in predators:
                if np.linalg.norm(p.state[:2] - prey_agent.state[:2]) < 0.5:
                    caught = True
                    break
            
            if caught:
                success_count += 1
                total_steps.append(step + 1)
                print(f"✅ Caught at step {step + 1}")
                break
        
        if not caught:
            print(f"❌ Failed to catch")
            total_steps.append(500)
        
        if visualize and episode == 0:
            env.show()
    
    # Statistics
    success_rate = success_count / num_episodes * 100
    avg_steps = np.mean(total_steps)
    
    print(f"\n📊 Evaluation Results:")
    print(f"Success Rate: {success_rate:.1f}% ({success_count}/{num_episodes})")
    print(f"Average Steps: {avg_steps:.1f}")
    
    return success_rate, avg_steps

if __name__ == '__main__':
    evaluate_rl_agent(visualize=True, num_episodes=5)

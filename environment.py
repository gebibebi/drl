"""
environment.py - Enhanced 2D Traffic Environment with Physics and Traffic Rules

This module implements a realistic pygame-based 2D traffic simulation with:
- Physics-based movement (inertia, friction, velocity-dependent turning)
- Traffic signs (stop signs, speed limits, yield signs)
- Enhanced state representation with multiple nearby vehicles
- Smooth continuous dynamics
"""

import pygame
import numpy as np
import random
import math
from typing import Tuple, List, Dict, Optional
from dataclasses import dataclass

# Environment constants
SCREEN_WIDTH = 1000
SCREEN_HEIGHT = 800
ROAD_WIDTH = 500
LANE_WIDTH = ROAD_WIDTH // 3
FPS = 60
DT = 1.0 / FPS  # Time step for physics

# Colors
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
GRAY = (128, 128, 128)
DARK_GRAY = (64, 64, 64)
RED = (255, 0, 0)
GREEN = (0, 255, 0)
YELLOW = (255, 255, 0)
BLUE = (0, 100, 255)
ORANGE = (255, 165, 0)
PURPLE = (128, 0, 128)

# Physics parameters
MAX_SPEED = 15.0  # Maximum speed (pixels per frame)
MAX_ACCELERATION = 0.3
MAX_BRAKE = 0.8
FRICTION = 0.02  # Velocity decay
MAX_STEERING_ANGLE = 0.15  # Maximum turning rate
TURN_SPEED_FACTOR = 0.7  # Turning is slower at high speeds

# Car parameters
CAR_WIDTH = 35
CAR_HEIGHT = 55

# Traffic sign types
@dataclass
class TrafficSign:
    """Represents a traffic sign"""
    x: int
    y: int
    sign_type: str  # 'STOP', 'SPEED_30', 'SPEED_50', 'YIELD'
    lane: int
    
    def get_speed_limit(self) -> Optional[float]:
        """Get speed limit from sign"""
        if self.sign_type == 'SPEED_30':
            return 5.0
        elif self.sign_type == 'SPEED_50':
            return 10.0
        return None

class TrafficLight:
    """Enhanced traffic light with timing information"""
    
    def __init__(self, x: int, y: int, lane: int):
        self.x = x
        self.y = y
        self.lane = lane
        self.state = "GREEN"
        self.timer = 0
        self.green_duration = 240
        self.yellow_duration = 90
        self.red_duration = 240
        
    def update(self):
        """Update traffic light state"""
        self.timer += 1
        
        if self.state == "GREEN" and self.timer >= self.green_duration:
            self.state = "YELLOW"
            self.timer = 0
        elif self.state == "YELLOW" and self.timer >= self.yellow_duration:
            self.state = "RED"
            self.timer = 0
        elif self.state == "RED" and self.timer >= self.red_duration:
            self.state = "GREEN"
            self.timer = 0
    
    def get_time_remaining(self) -> float:
        """Get time remaining in current state (normalized 0-1)"""
        if self.state == "GREEN":
            return 1.0 - (self.timer / self.green_duration)
        elif self.state == "YELLOW":
            return 1.0 - (self.timer / self.yellow_duration)
        else:  # RED
            return 1.0 - (self.timer / self.red_duration)
    
    def draw(self, screen: pygame.Surface):
        """Draw traffic light"""
        color = GREEN if self.state == "GREEN" else (YELLOW if self.state == "YELLOW" else RED)
        pygame.draw.circle(screen, color, (self.x, self.y), 18)
        pygame.draw.circle(screen, BLACK, (self.x, self.y), 18, 3)
        
        # Draw timer bar
        bar_width = 40
        bar_height = 5
        bar_x = self.x - bar_width // 2
        bar_y = self.y + 25
        pygame.draw.rect(screen, DARK_GRAY, (bar_x, bar_y, bar_width, bar_height))
        progress = self.get_time_remaining() * bar_width
        pygame.draw.rect(screen, color, (bar_x, bar_y, int(progress), bar_height))

class NPCCar:
    """NPC car with physics-based movement"""
    
    def __init__(self, x: float, y: float, lane: int, speed: float, car_type: str = "normal"):
        self.x = x
        self.y = y
        self.lane = lane
        self.speed = speed
        self.target_speed = speed
        self.width = CAR_WIDTH
        self.height = CAR_HEIGHT
        self.car_type = car_type  # 'normal', 'slow', 'fast'
        self.acceleration = 0.1
        
    def update(self, traffic_lights: List[TrafficLight], npc_cars: List['NPCCar']):
        """Update NPC car with simple AI behavior"""
        # Check traffic light ahead
        for light in traffic_lights:
            if light.lane == self.lane:
                distance = abs(self.y - light.y)
                if light.y < self.y and distance < 150:
                    if light.state == "RED" or light.state == "YELLOW":
                        # Slow down for red/yellow light
                        brake_distance = self.speed ** 2 / (2 * 0.2)
                        if distance < brake_distance + 20:
                            self.target_speed = max(0, self.speed - 0.3)
                    else:
                        self.target_speed = 6.0 if self.car_type == "normal" else (4.0 if self.car_type == "slow" else 8.0)
        
        # Check car ahead with better collision avoidance
        min_distance = float('inf')
        for other in npc_cars:
            if other != self and other.lane == self.lane and other.y < self.y:
                distance = self.y - other.y
                if distance < min_distance:
                    min_distance = distance
        
        # Maintain safe following distance with stronger braking
        if min_distance < 80:  # Increased threshold
            self.target_speed = max(0, self.speed - 0.4)  # Stronger braking
        elif min_distance < 120:
            self.target_speed = max(0, self.speed - 0.2)
        
        # Smooth acceleration/deceleration
        if self.speed < self.target_speed:
            self.speed = min(self.target_speed, self.speed + self.acceleration)
        elif self.speed > self.target_speed:
            self.speed = max(self.target_speed, self.speed - 0.2)
        
        # Apply friction
        self.speed *= (1 - FRICTION)
        
        # Move
        self.y += self.speed
        
    def draw(self, screen: pygame.Surface):
        """Draw NPC car"""
        color = ORANGE if self.car_type == "normal" else (GRAY if self.car_type == "slow" else RED)
        pygame.draw.rect(screen, color, 
                        (int(self.x - self.width // 2), 
                         int(self.y - self.height // 2),
                         self.width, self.height), border_radius=5)
        pygame.draw.rect(screen, BLACK, 
                        (int(self.x - self.width // 2), 
                         int(self.y - self.height // 2),
                         self.width, self.height), 2, border_radius=5)

class PhysicsCar:
    """Agent car with realistic physics"""
    
    def __init__(self, x: float, y: float, lane: int):
        self.x = x
        self.y = y
        self.lane = lane
        self.velocity = 3.0  # Forward velocity
        self.lateral_velocity = 0.0  # Sideways velocity
        self.angle = -math.pi / 2  # Facing up
        self.width = CAR_WIDTH
        self.height = CAR_HEIGHT
        
        # Physics state
        self.acceleration_input = 0.0
        self.steering_input = 0.0
        
        # Smoothness tracking
        self.prev_acceleration = 0.0
        self.prev_steering = 0.0
        self.jerk = 0.0  # Rate of change of acceleration
        
    def apply_action(self, acceleration: float, steering: float):
        """
        Apply continuous control inputs
        
        Args:
            acceleration: Acceleration input in range [-1, 1] (negative for braking)
            steering: Steering input in range [-1, 1] (negative for left)
        """
        # Clip inputs
        self.acceleration_input = np.clip(acceleration, -1.0, 1.0)
        self.steering_input = np.clip(steering, -1.0, 1.0)
        
        # Calculate jerk (smoothness metric)
        self.jerk = abs(self.acceleration_input - self.prev_acceleration)
        self.prev_acceleration = self.acceleration_input
        self.prev_steering = self.steering_input
        
    def update(self, road_left: int, road_right: int, lane_centers: List[int]):
        """Update car physics"""
        # Apply acceleration/braking
        if self.acceleration_input > 0:
            # Accelerate
            self.velocity += self.acceleration_input * MAX_ACCELERATION
        else:
            # Brake
            self.velocity += self.acceleration_input * MAX_BRAKE
        
        # Apply friction
        self.velocity *= (1 - FRICTION)
        
        # Clamp velocity
        self.velocity = np.clip(self.velocity, 0, MAX_SPEED)
        
        # Apply steering (velocity-dependent)
        if abs(self.velocity) > 0.1:
            turn_rate = self.steering_input * MAX_STEERING_ANGLE
            # Reduce turning at high speeds
            speed_factor = 1.0 - (self.velocity / MAX_SPEED) * (1 - TURN_SPEED_FACTOR)
            turn_rate *= speed_factor
            
            # Update lateral velocity for lane changes
            self.lateral_velocity = turn_rate * self.velocity * 2
        else:
            self.lateral_velocity *= 0.9  # Decay lateral velocity
        
        # Update position - FORWARD is NEGATIVE Y (screen coordinates)
        self.y -= self.velocity * DT * 60  # Move UP (negative y)
        self.x += self.lateral_velocity * DT * 60  # Move sideways
        
        # Update lane based on x position
        for i, center in enumerate(lane_centers):
            if abs(self.x - center) < LANE_WIDTH // 3:
                self.lane = i
                break
        
        # Clamp to road boundaries
        self.x = np.clip(self.x, road_left + self.width // 2, 
                        road_right - self.width // 2)
        
    def get_rect(self) -> pygame.Rect:
        """Get car bounding rectangle"""
        return pygame.Rect(
            int(self.x - self.width // 2),
            int(self.y - self.height // 2),
            self.width,
            self.height
        )

class EnhancedTrafficEnvironment:
    """Enhanced traffic environment with physics and traffic rules"""
    
    def __init__(self, render_mode: bool = True, difficulty: int = 1):
        self.render_mode = render_mode
        self.difficulty = difficulty
        
        if render_mode:
            pygame.init()
            self.screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
            pygame.display.set_caption("Enhanced Autonomous Car Training")
            self.clock = pygame.time.Clock()
            self.font = pygame.font.Font(None, 20)
            self.font_large = pygame.font.Font(None, 28)
        
        # Road setup
        self.road_left = (SCREEN_WIDTH - ROAD_WIDTH) // 2
        self.road_right = self.road_left + ROAD_WIDTH
        self.lane_centers = [
            self.road_left + LANE_WIDTH // 2,
            self.road_left + LANE_WIDTH + LANE_WIDTH // 2,
            self.road_left + 2 * LANE_WIDTH + LANE_WIDTH // 2
        ]
        
        # Agent car with physics
        self.agent = PhysicsCar(self.lane_centers[1], SCREEN_HEIGHT - 100, 1)
        
        # Traffic elements
        self.traffic_lights: List[TrafficLight] = []
        self.traffic_signs: List[TrafficSign] = []
        self.npc_cars: List[NPCCar] = []
        
        # Spawn control
        self.spawn_timer = 0
        self.spawn_interval = max(40, 80 - difficulty * 15)
        
        # Episode tracking
        self.episode_reward = 0
        self.steps = 0
        self.done = False
        
        # Violation tracking
        self.collision_count = 0
        self.red_light_violations = 0
        self.speed_violations = 0
        self.stop_sign_violations = 0
        self.smoothness_score = 0
        
        # Destination
        self.destination_y = 100
        
        # Current speed limit
        self.current_speed_limit = 10.0
        
        self._initialize_traffic_elements()
        
    def _initialize_traffic_elements(self):
        """Initialize traffic lights and signs"""
        # Traffic lights at fixed positions
        positions = [200, 400, 600]
        for pos in positions:
            for i in range(3):
                self.traffic_lights.append(
                    TrafficLight(self.lane_centers[i], pos, i)
                )
        
        # Traffic signs
        sign_positions = [
            (150, 0, 'SPEED_30'),
            (350, 1, 'SPEED_50'),
            (550, 2, 'STOP'),
            (700, 1, 'YIELD')
        ]
        
        for y, lane, sign_type in sign_positions:
            self.traffic_signs.append(
                TrafficSign(self.lane_centers[lane], y, sign_type, lane)
            )
    
    def reset(self) -> np.ndarray:
        """Reset environment"""
        self.agent = PhysicsCar(self.lane_centers[1], SCREEN_HEIGHT - 100, 1)
        self.agent_start_y = SCREEN_HEIGHT - 100  # Store starting position
        self._prev_agent_y = SCREEN_HEIGHT - 100  # Initialize previous position for progress tracking
        
        self.npc_cars.clear()
        self.spawn_timer = 0
        
        # Reset traffic lights with random phase
        for light in self.traffic_lights:
            light.timer = random.randint(0, light.green_duration)
            light.state = random.choice(["GREEN", "RED"])
        
        self.episode_reward = 0
        self.steps = 0
        self.done = False
        self.collision_count = 0
        self.red_light_violations = 0
        self.speed_violations = 0
        self.stop_sign_violations = 0
        self.smoothness_score = 0
        self.current_speed_limit = 10.0
        
        return self._get_state()
    
    def _get_state(self) -> np.ndarray:
        """
        Enhanced state representation (40 dimensions):
        - Agent state: x, y, velocity, lateral_velocity, lane (one-hot: 3), 
          acceleration_input, steering_input (8)
        - Nearest traffic light: distance, state (one-hot: 3), time_remaining (5)
        - Nearest traffic sign: distance, type (one-hot: 4), speed_limit (6)
        - Nearby cars: front, front-left, front-right, rear, side-left, side-right
          Each: distance, relative_velocity (12)
        - Current speed limit (1)
        - Distances to lane centers (3)
        - Smoothness metrics: jerk, steering_change (2)
        - Progress: normalized y position (1)
        Total: 38 dimensions
        """
        state_vector = []
        
        # Agent state (8 dimensions)
        state_vector.append(self.agent.x / SCREEN_WIDTH)
        state_vector.append(self.agent.y / SCREEN_HEIGHT)
        state_vector.append(self.agent.velocity / MAX_SPEED)
        state_vector.append(self.agent.lateral_velocity / MAX_SPEED)
        
        # Lane one-hot encoding (3)
        lane_encoding = [0, 0, 0]
        lane_encoding[self.agent.lane] = 1
        state_vector.extend(lane_encoding)
        
        state_vector.append(self.agent.acceleration_input)
        state_vector.append(self.agent.steering_input)
        
        # Nearest traffic light in current lane (5 dimensions)
        nearest_light = self._get_nearest_traffic_light()
        if nearest_light:
            distance = abs(self.agent.y - nearest_light.y) / SCREEN_HEIGHT
            state_vector.append(distance)
            
            light_state = [0, 0, 0]  # GREEN, YELLOW, RED
            if nearest_light.state == "GREEN":
                light_state[0] = 1
            elif nearest_light.state == "YELLOW":
                light_state[1] = 1
            else:
                light_state[2] = 1
            state_vector.extend(light_state)
            state_vector.append(nearest_light.get_time_remaining())
        else:
            state_vector.extend([1.0, 0, 0, 0, 0])
        
        # Nearest traffic sign (6 dimensions)
        nearest_sign = self._get_nearest_traffic_sign()
        if nearest_sign:
            distance = abs(self.agent.y - nearest_sign.y) / SCREEN_HEIGHT
            state_vector.append(distance)
            
            sign_type = [0, 0, 0, 0]  # STOP, SPEED_30, SPEED_50, YIELD
            if nearest_sign.sign_type == "STOP":
                sign_type[0] = 1
            elif nearest_sign.sign_type == "SPEED_30":
                sign_type[1] = 1
            elif nearest_sign.sign_type == "SPEED_50":
                sign_type[2] = 1
            else:
                sign_type[3] = 1
            state_vector.extend(sign_type)
            
            speed_limit = nearest_sign.get_speed_limit() or 0
            state_vector.append(speed_limit / MAX_SPEED)
        else:
            state_vector.extend([1.0, 0, 0, 0, 0, self.current_speed_limit / MAX_SPEED])
        
        # Nearby cars (12 dimensions: 6 positions × 2 features each)
        car_info = self._get_nearby_cars_info()
        for pos in ['front', 'front_left', 'front_right', 'rear', 'side_left', 'side_right']:
            if pos in car_info:
                state_vector.append(car_info[pos]['distance'] / SCREEN_HEIGHT)
                state_vector.append(car_info[pos]['relative_velocity'] / MAX_SPEED)
            else:
                state_vector.extend([1.0, 0.0])
        
        # Current speed limit (1)
        state_vector.append(self.current_speed_limit / MAX_SPEED)
        
        # Distances to lane centers (3)
        for center in self.lane_centers:
            state_vector.append(abs(self.agent.x - center) / ROAD_WIDTH)
        
        # Smoothness metrics (2)
        state_vector.append(self.agent.jerk)
        state_vector.append(abs(self.agent.steering_input - self.agent.prev_steering))
        
        # Progress (1)
        state_vector.append(1.0 - (self.agent.y / SCREEN_HEIGHT))
        
        return np.array(state_vector, dtype=np.float32)
    
    def _get_nearest_traffic_light(self) -> Optional[TrafficLight]:
        """Get nearest traffic light in current lane ahead"""
        nearest = None
        min_dist = float('inf')
        
        for light in self.traffic_lights:
            if light.lane == self.agent.lane and light.y < self.agent.y:
                dist = self.agent.y - light.y
                if dist < min_dist:
                    min_dist = dist
                    nearest = light
        
        return nearest
    
    def _get_nearest_traffic_sign(self) -> Optional[TrafficSign]:
        """Get nearest traffic sign ahead"""
        nearest = None
        min_dist = float('inf')
        
        for sign in self.traffic_signs:
            if sign.y < self.agent.y:
                dist = self.agent.y - sign.y
                if dist < min_dist:
                    min_dist = dist
                    nearest = sign
        
        return nearest
    
    def _get_nearby_cars_info(self) -> Dict:
        """Get information about nearby cars in 6 positions"""
        info = {}
        
        # Define search zones
        zones = {
            'front': (self.agent.lane, -200, -20),
            'front_left': (max(0, self.agent.lane - 1), -150, -20),
            'front_right': (min(2, self.agent.lane + 1), -150, -20),
            'rear': (self.agent.lane, 20, 200),
            'side_left': (max(0, self.agent.lane - 1), -50, 50),
            'side_right': (min(2, self.agent.lane + 1), -50, 50)
        }
        
        for zone_name, (target_lane, y_min, y_max) in zones.items():
            nearest_car = None
            min_distance = float('inf')
            
            for npc in self.npc_cars:
                if npc.lane == target_lane:
                    relative_y = npc.y - self.agent.y
                    if y_min <= relative_y <= y_max:
                        distance = abs(relative_y)
                        if distance < min_distance:
                            min_distance = distance
                            nearest_car = npc
            
            if nearest_car:
                info[zone_name] = {
                    'distance': min_distance,
                    'relative_velocity': nearest_car.speed - self.agent.velocity
                }
        
        return info
    
    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, Dict]:
        """
        Execute continuous action
        
        Args:
            action: [acceleration, steering] in range [-1, 1]
        """
        self.steps += 1
        reward = 0
        info = {}
        
        # Apply action
        acceleration, steering = action[0], action[1]
        self.agent.apply_action(acceleration, steering)
        
        # Update physics
        self.agent.update(self.road_left, self.road_right, self.lane_centers)
        
        # Update environment
        self._update_npc_cars()
        self._spawn_npc_cars()
        self._update_traffic_lights()
        
        # Reward for forward movement (progress toward destination)
        # Store previous y position to calculate actual movement
        if not hasattr(self, '_prev_agent_y'):
            self._prev_agent_y = self.agent.y
        
        forward_progress = (self._prev_agent_y - self.agent.y)  # Negative y = forward
        if forward_progress > 0:  # Moving forward
            reward += forward_progress * 0.5  # Reward actual forward movement
        else:  # Moving backward or standing still
            reward -= 2.0  # Penalty for not moving forward
        
        self._prev_agent_y = self.agent.y  # Update for next step
        
        # Strong penalty for moving sideways instead of forward
        if abs(self.agent.lateral_velocity) > abs(self.agent.velocity):
            reward -= 3.0  # Punish sideways movement
        
        # Penalty for going too slow (encourage forward movement)
        if self.agent.velocity < 2.0:
            reward -= 1.5  # Strong penalty for slow/stopped
        
        # Small reward for maintaining good forward speed
        if 3.0 < self.agent.velocity < self.current_speed_limit:
            reward += 0.1  # Reduced from 0.2
        
        # Smoothness reward (penalize jerk)
        smoothness_penalty = self.agent.jerk * 2.0
        reward -= smoothness_penalty
        self.smoothness_score += smoothness_penalty
        
        # Check traffic light compliance
        light_reward, light_violation = self._check_traffic_light_compliance()
        reward += light_reward
        if light_violation:
            self.red_light_violations += 1
        
        # Check speed limit compliance
        speed_reward, speed_violation = self._check_speed_limit_compliance()
        reward += speed_reward
        if speed_violation:
            self.speed_violations += 1
        
        # Check stop sign compliance
        stop_reward, stop_violation = self._check_stop_sign_compliance()
        reward += stop_reward
        if stop_violation:
            self.stop_sign_violations += 1
        
        # Check collisions
        if self._check_collision():
            reward -= 100
            self.collision_count += 1
            self.done = True
            info['collision'] = True
            return self._get_state(), reward, self.done, info
        
        # Check if left road
        if self.agent.x <= self.road_left or self.agent.x >= self.road_right:
            reward -= 50
            self.done = True
            info['out_of_bounds'] = True
            return self._get_state(), reward, self.done, info
        
        # Reward for staying centered in lane (REDUCED and conditional)
        lane_center = self.lane_centers[self.agent.lane]
        lane_center_distance = abs(self.agent.x - lane_center)
        if lane_center_distance < LANE_WIDTH // 6 and self.agent.velocity > 2.0:
            reward += 0.05  # Only reward if also moving forward
        
        # Reward for maintaining safe following distance
        car_info = self._get_nearby_cars_info()
        if 'front' in car_info:
            distance = car_info['front']['distance']
            if distance < 40:
                reward -= 5.0  # Too close
            elif distance < 60:
                reward -= 1.0  # Getting close
            elif 80 < distance < 120:
                reward += 0.5  # Good following distance
        
        # Check if reached destination
        if self.agent.y <= self.destination_y:
            reward += 500  # INCREASED from 200 - make goal very attractive
            self.done = True
            info['success'] = True
            return self._get_state(), reward, self.done, info
        
        # Episode timeout
        if self.steps > 3000:
            self.done = True
        
        self.episode_reward += reward
        
        return self._get_state(), reward, self.done, info
    
    def _check_traffic_light_compliance(self) -> Tuple[float, bool]:
        """Check if agent is complying with traffic lights"""
        reward = 0
        violation = False
        
        nearest_light = self._get_nearest_traffic_light()
        if nearest_light:
            distance = self.agent.y - nearest_light.y
            
            if 10 < distance < 120:
                if nearest_light.state == "RED":
                    if self.agent.velocity > 0.5 and distance < 50:
                        # Running red light
                        reward -= 30
                        violation = True
                    elif self.agent.velocity < 0.5 and distance > 20:
                        # Stopped at red light (good)
                        reward += 2.0
                elif nearest_light.state == "YELLOW":
                    # Should slow down
                    if self.agent.velocity > self.current_speed_limit * 0.5:
                        reward -= 1.0
                    else:
                        reward += 1.0
                elif nearest_light.state == "GREEN":
                    # Can proceed
                    if self.agent.velocity > 1.0:
                        reward += 0.5
        
        return reward, violation
    
    def _check_speed_limit_compliance(self) -> Tuple[float, bool]:
        """Check speed limit compliance"""
        reward = 0
        violation = False
        
        if self.agent.velocity > self.current_speed_limit * 1.2:
            # Significant speeding
            reward -= 3.0
            violation = True
        elif self.agent.velocity > self.current_speed_limit * 1.05:
            # Slight speeding
            reward -= 1.0
        elif self.agent.velocity > self.current_speed_limit * 0.6:
            # Good speed
            reward += 0.5
        
        return reward, violation
    
    def _check_stop_sign_compliance(self) -> Tuple[float, bool]:
        """Check stop sign compliance"""
        reward = 0
        violation = False
        
        for sign in self.traffic_signs:
            if sign.sign_type == "STOP" and sign.lane == self.agent.lane:
                distance = self.agent.y - sign.y
                
                if 10 < distance < 80:
                    if self.agent.velocity > 0.5 and distance < 40:
                        # Didn't stop at stop sign
                        reward -= 20
                        violation = True
                    elif self.agent.velocity < 0.5 and distance > 20:
                        # Properly stopped
                        reward += 3.0
        
        return reward, violation
    
    def _update_npc_cars(self):
        """Update NPC cars"""
        for npc in self.npc_cars[:]:
            npc.update(self.traffic_lights, self.npc_cars)
            if npc.y > SCREEN_HEIGHT + 50:
                self.npc_cars.remove(npc)
    
    def _spawn_npc_cars(self):
        """Spawn NPC cars with collision checking"""
        self.spawn_timer += 1
        if self.spawn_timer >= self.spawn_interval:
            self.spawn_timer = 0
            lane = random.randint(0, 2)
            
            # Check if lane is clear at spawn position
            spawn_y = -50
            can_spawn = True
            for existing_npc in self.npc_cars:
                if existing_npc.lane == lane:
                    distance = abs(existing_npc.y - spawn_y)
                    if distance < 150:  # Minimum spacing between cars
                        can_spawn = False
                        break
            
            if not can_spawn:
                return  # Skip spawning this frame
            
            # Vary NPC types
            car_type = random.choices(
                ['normal', 'slow', 'fast'],
                weights=[0.6, 0.2, 0.2]
            )[0]
            
            speed = {
                'normal': random.uniform(4.0, 6.0),
                'slow': random.uniform(2.5, 4.0),
                'fast': random.uniform(6.0, 8.0)
            }[car_type]
            
            npc = NPCCar(self.lane_centers[lane], spawn_y, lane, speed, car_type)
            self.npc_cars.append(npc)
    
    def _update_traffic_lights(self):
        """Update traffic lights"""
        for light in self.traffic_lights:
            light.update()
        
        # Update current speed limit based on nearest sign
        nearest_sign = self._get_nearest_traffic_sign()
        if nearest_sign:
            distance = self.agent.y - nearest_sign.y
            if 0 < distance < 200:
                limit = nearest_sign.get_speed_limit()
                if limit:
                    self.current_speed_limit = limit
    
    def _check_collision(self) -> bool:
        """Check collision with NPC cars"""
        agent_rect = self.agent.get_rect()
        
        for npc in self.npc_cars:
            npc_rect = pygame.Rect(
                int(npc.x - npc.width // 2),
                int(npc.y - npc.height // 2),
                npc.width,
                npc.height
            )
            if agent_rect.colliderect(npc_rect):
                return True
        return False
    
    def render(self, episode: int = 0):
        """Render environment"""
        if not self.render_mode:
            return
        
        self.screen.fill(GREEN)
        
        # Draw road
        pygame.draw.rect(self.screen, GRAY, 
                        (self.road_left, 0, ROAD_WIDTH, SCREEN_HEIGHT))
        
        # Draw lane markings
        for i in range(1, 3):
            x = self.road_left + i * LANE_WIDTH
            for y in range(0, SCREEN_HEIGHT, 40):
                pygame.draw.rect(self.screen, WHITE, (x - 2, y, 4, 20))
        
        # Draw road edges
        pygame.draw.rect(self.screen, WHITE, 
                        (self.road_left, 0, 5, SCREEN_HEIGHT))
        pygame.draw.rect(self.screen, WHITE, 
                        (self.road_right - 5, 0, 5, SCREEN_HEIGHT))
        
        # Draw destination line
        pygame.draw.rect(self.screen, GREEN, 
                        (self.road_left, self.destination_y, ROAD_WIDTH, 8))
        
        # Draw traffic signs
        for sign in self.traffic_signs:
            self._draw_traffic_sign(sign)
        
        # Draw traffic lights
        for light in self.traffic_lights:
            light.draw(self.screen)
        
        # Draw NPC cars
        for npc in self.npc_cars:
            npc.draw(self.screen)
        
        # Draw agent car (blue)
        agent_rect = self.agent.get_rect()
        pygame.draw.rect(self.screen, BLUE, agent_rect, border_radius=5)
        pygame.draw.rect(self.screen, BLACK, agent_rect, 2, border_radius=5)
        
        # Draw direction indicator
        indicator_length = 20
        end_x = self.agent.x + math.sin(self.agent.angle) * indicator_length
        end_y = self.agent.y + math.cos(self.agent.angle) * indicator_length
        pygame.draw.line(self.screen, YELLOW, 
                        (int(self.agent.x), int(self.agent.y)),
                        (int(end_x), int(end_y)), 3)
        
        # Draw info panel
        self._draw_info_panel(episode)
        
        pygame.display.flip()
        self.clock.tick(FPS)
    
    def _draw_traffic_sign(self, sign: TrafficSign):
        """Draw traffic sign"""
        size = 30
        x, y = sign.x, sign.y
        
        if sign.sign_type == "STOP":
            # Octagon
            points = []
            for i in range(8):
                angle = i * math.pi / 4
                px = x + size * math.cos(angle)
                py = y + size * math.sin(angle)
                points.append((px, py))
            pygame.draw.polygon(self.screen, RED, points)
            pygame.draw.polygon(self.screen, WHITE, points, 3)
            
            text = self.font.render("STOP", True, WHITE)
            text_rect = text.get_rect(center=(x, y))
            self.screen.blit(text, text_rect)
            
        elif sign.sign_type.startswith("SPEED"):
            # Circle
            pygame.draw.circle(self.screen, WHITE, (int(x), int(y)), size)
            pygame.draw.circle(self.screen, RED, (int(x), int(y)), size, 4)
            
            speed_text = sign.sign_type.split("_")[1]
            text = self.font.render(speed_text, True, BLACK)
            text_rect = text.get_rect(center=(x, y))
            self.screen.blit(text, text_rect)
            
        elif sign.sign_type == "YIELD":
            # Triangle
            points = [
                (x, y - size),
                (x - size, y + size),
                (x + size, y + size)
            ]
            pygame.draw.polygon(self.screen, WHITE, points)
            pygame.draw.polygon(self.screen, RED, points, 4)
    
    def _draw_info_panel(self, episode: int):
        """Draw information panel"""
        panel_x = 10
        panel_y = 10
        line_height = 22
        
        # Background panel
        panel_width = 280
        panel_height = 240
        pygame.draw.rect(self.screen, (0, 0, 0, 180), 
                        (panel_x - 5, panel_y - 5, panel_width, panel_height))
        pygame.draw.rect(self.screen, WHITE, 
                        (panel_x - 5, panel_y - 5, panel_width, panel_height), 2)
        
        # Info texts
        texts = [
            f"Episode: {episode}",
            f"Reward: {self.episode_reward:.1f}",
            f"Steps: {self.steps}",
            f"Speed: {self.agent.velocity:.2f} / {self.current_speed_limit:.1f}",
            f"Accel: {self.agent.acceleration_input:.2f}",
            f"Steering: {self.agent.steering_input:.2f}",
            f"Lane: {self.agent.lane + 1}",
            f"Collisions: {self.collision_count}",
            f"Red Lights: {self.red_light_violations}",
            f"Speeding: {self.speed_violations}",
            f"Stop Signs: {self.stop_sign_violations}"
        ]
        
        for i, text_str in enumerate(texts):
            text = self.font.render(text_str, True, WHITE)
            self.screen.blit(text, (panel_x, panel_y + i * line_height))
        
        # Speed bar
        bar_y = panel_y + len(texts) * line_height + 5
        bar_width = 200
        bar_height = 15
        
        pygame.draw.rect(self.screen, DARK_GRAY, 
                        (panel_x, bar_y, bar_width, bar_height))
        
        speed_ratio = min(self.agent.velocity / MAX_SPEED, 1.0)
        speed_bar_width = int(bar_width * speed_ratio)
        
        # Color based on speed compliance
        if self.agent.velocity > self.current_speed_limit * 1.2:
            bar_color = RED
        elif self.agent.velocity > self.current_speed_limit:
            bar_color = ORANGE
        else:
            bar_color = GREEN
        
        pygame.draw.rect(self.screen, bar_color, 
                        (panel_x, bar_y, speed_bar_width, bar_height))
        pygame.draw.rect(self.screen, WHITE, 
                        (panel_x, bar_y, bar_width, bar_height), 2)
        
        # Speed limit marker
        limit_x = panel_x + int(bar_width * (self.current_speed_limit / MAX_SPEED))
        pygame.draw.line(self.screen, YELLOW, 
                        (limit_x, bar_y), (limit_x, bar_y + bar_height), 3)
    
    def close(self):
        """Close environment"""
        if self.render_mode:
            pygame.quit()
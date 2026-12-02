"""
Problem 1: Dynamical System and Control — Flappy Bird

Coordinate system: y=0 at the bottom of the screen, increasing upward.
Rendering converts to pygame screen coordinates via: screen_y = WINDOW_HEIGHT - y.

Controls (keyboard):
  SPACE   — flap (manual mode) / human flap (human-in-loop mode)
  M       — cycle through modes: manual → pid → mpc → human_in_loop
  R       — reset game
  ESC     — quit
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

import pygame

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
WINDOW_WIDTH: int = 800
WINDOW_HEIGHT: int = 500
FPS: int = 60
GRAVITY: float = -80.0  # vertical acceleration (world coords, downward)
FLAP_FORCE: float = 100.0  # upward velocity given per manual flap (world coords)
BG_COLOR = (135, 206, 235)

MODES = ["manual", "pid", "mpc", "human_in_loop"]


# ---------------------------------------------------------------------------
# Bird
# ---------------------------------------------------------------------------
@dataclass
class Bird:
    x: float = 100.0
    y: float = WINDOW_HEIGHT / 2  # world y (0 = bottom)
    vx: float = 100.0  # horizontal speed (pixels/s); increases with score
    vy: float = 0.0  # vertical velocity (world coords; positive = up)
    w: float = 20.0
    h: float = 20.0


def bird_motion(bird: Bird, control: float, dt: float) -> None:
    """Update bird position and velocity.

    Args:
        bird:    Bird state (modified in place).
        control: Vertical acceleration input from the controller (world coords).
        dt:      Time step in seconds.
    """
    bird.vy += (GRAVITY + control) * dt
    bird.y += bird.vy * dt
    # Clamp to floor only; ceiling is handled by the loose out-of-bounds check.
    bird.y = max(0.0, bird.y)


# ---------------------------------------------------------------------------
# Pipe
# ---------------------------------------------------------------------------
@dataclass
class Pipe:
    x: float = float(WINDOW_WIDTH)
    h: float = 150.0  # height of the bottom pipe section (world y from bottom)
    gap: float = 120.0  # vertical gap between bottom and top pipe sections
    w: float = 60.0


def pipe_motion(pipe: Pipe, bird: Bird, dt: float) -> bool:
    """Move pipe leftward relative to the bird and reset when off-screen.

    Args:
        pipe:  Pipe state (modified in place).
        bird:  Bird state (provides horizontal speed).
        dt:    Time step in seconds.

    Returns:
        True when the pipe resets (bird successfully passed a gap).
    """
    pipe.x -= bird.vx * dt

    if pipe.x + pipe.w < 0:
        pipe.x = float(WINDOW_WIDTH)
        pipe.h = random.uniform(60.0, WINDOW_HEIGHT - pipe.gap - 60.0)
        return True  # bird cleared a pipe

    return False


# ---------------------------------------------------------------------------
# Collision
# ---------------------------------------------------------------------------
def check_collision(bird: Bird, pipe: Pipe) -> bool:
    """Return True if the bird overlaps with any part of the pipe."""
    bx1, bx2 = bird.x, bird.x + bird.w
    by1, by2 = bird.y, bird.y + bird.h

    px1, px2 = pipe.x, pipe.x + pipe.w

    if bx2 <= px1 or bx1 >= px2:
        return False  # no horizontal overlap

    gap_bottom = pipe.h
    gap_top = pipe.h + pipe.gap

    # Collision if bird is below the gap bottom or above the gap top
    return by1 < gap_bottom or by2 > gap_top


# ---------------------------------------------------------------------------
# 1.1  PID Controller
# ---------------------------------------------------------------------------
@dataclass
class PIDController:
    # highscore: 74, kp: 2.8, ki: 0.4, kd: 3.0
    Kp: float = 2.8         # proportional - current height error
    Ki: float = 0.4000      # integral - accumulated past error
    Kd: float = 3.0         # derivative - dampling/velocity
    error_accumulator: float = 0.0
    prev_error: float = 0.0
    max_accumulator: float = 200.0
    dt: float = 1.0 / 60.0

    def reset(self) -> None:
        """Reset the controller state."""
        self.error_accumulator = 0.0
        self.prev_error = 0.0

    def calc_input(
        self,
        set_point: float,
        process_var: float,
        velocity: float = 0.0,
        umin: float = -500.0,
        umax: float = 500.0,
    ) -> float:
        """Calculate the PID control signal.

        Args:
            set_point:   Target value (desired height).
            process_var: Current measured value (current height).
            velocity:    Current vertical velocity (for derivative/feedforward).
            umin:        Minimum control output.
            umax:        Maximum control output.

        Returns:
            Clamped control signal in [umin, umax].
        """
        error = set_point - process_var
        
        # 1. Accumulate error over time and clamp to prevent integral windup
        # during large pipe height transitions or game resets.
        self.error_accumulator += error * self.dt
        self.error_accumulator = max(
            -self.max_accumulator,
            min(self.max_accumulator, self.error_accumulator),
        )
        
        # 2. Derivative via negative vertical velocity (-vy) rather than
        # finite-difference error derivative to avoid derivative kick when a
        # new random pipe height shifts set_point instantaneously.
        derivative = -velocity
        
        # 3. Combine proportional, integral, and derivative control terms.
        u = (
            self.Kp * error
            + self.Ki * self.error_accumulator
            + self.Kd * derivative
        )
        
        # 4. Enforce physical/actuator acceleration bounds.
        u_clamped = max(umin, min(umax, u))

        # 5. Record current error for state consistency across time steps.
        self.prev_error = error
        
        return u_clamped


# ---------------------------------------------------------------------------
# 1.2  MPC Controller
# ---------------------------------------------------------------------------
class MPCController:
    """Model Predictive Controller for the Flappy Bird game.

    Optimizes a sequence of control inputs over a finite prediction horizon
    by simulating the bird dynamics and minimising a cost function.
    """
    # highscore: 120
    def __init__(
        self,
        horizon: int = 30,
        dt: float = 1.0 / 60.0,
        umin: float = -500.0,
        umax: float = 500.0,
    ) -> None:
        self.horizon = horizon
        self.dt = dt
        self.umin = umin
        self.umax = umax
        # Warm-start: shift the previous solution by one step each call.
        self._last_inputs: list[float] = [0.0] * horizon

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _simulate(
        self,
        y0: float,
        vy0: float,
        inputs: list[float],
    ) -> list[tuple[float, float]]:
        """Simulate bird vertical dynamics over the prediction horizon.

        Args:
            y0:     Initial y position (world coords).
            vy0:    Initial vertical velocity.
            inputs: Control inputs, one per time step.

        Returns:
            List of (y, vy) for each step.
        """
        states: list[tuple[float, float]] = []
        y, vy = y0, vy0
        for u in inputs:
            vy += (GRAVITY + u) * self.dt
            y += vy * self.dt
            y = max(0.0, min(float(WINDOW_HEIGHT), y))
            states.append((y, vy))
        return states

    def _cost(
        self,
        states: list[tuple[float, float]],
        target: float,
        inputs: list[float],
    ) -> float:
        """Evaluate the MPC cost for a candidate input sequence.

        Args:
            states: Simulated (y, vy) pairs over the horizon.
            target: Desired y position (centre of the pipe gap).
            inputs: Corresponding control inputs.

        Returns:
            Scalar cost (lower is better).
        """
        
        tracking_weight = 1.0
        terminal_weight = 3.0
        effort_weight = 0.002
        smoothness_weight = 0.005
        boundary_penalty = 1e6

        total = 0.0
        prev_u = inputs[0] if inputs else 0.0

        for idx, ((y, _vy), u) in enumerate(zip(states, inputs)):
            err = y - target
            step_weight = terminal_weight if idx == len(states) - 1 else tracking_weight
            total += step_weight * (err * err)
            total += effort_weight * (u * u)
            total += smoothness_weight * ((u - prev_u) ** 2)
            prev_u = u

            # Penalize hitting or crossing floor/ceiling limits
            if y <= 5.0 or y >= WINDOW_HEIGHT - 5.0:
                total += boundary_penalty
        
        return total

    def _optimize(
        self, 
        y0: float, 
        vy0: float, 
        target: float,
        umin: float | None = None,
        umax: float | None = None,
    ) -> list[float]:
        """Find the input sequence that minimises self._cost().

        TODO (1.2): Replace this stub with a real optimisation method.
        """
        # Stub: return zero inputs (bird will fall).
        # return [0.0] * self.horizon
        
        lo = self.umin if umin is None else umin
        hi = self.umax if umax is None else umax

        def clamp_seq(seq: list[float]) -> list[float]:
            return [max(lo, min(hi, val)) for val in seq]

        # Seed with shifted previous plan or gravity-compensating baseline
        if len(self._last_inputs) == self.horizon:
            best_seq = clamp_seq(self._last_inputs)
        else:
            best_seq = clamp_seq([-GRAVITY] * self.horizon)

        best_cost = self._cost(self._simulate(y0, vy0, best_seq), target, best_seq)

        # Deterministic/fast local coordinate & multi-step perturbations
        step_sizes = [120.0, 60.0, 25.0]
        for step in step_sizes:
            for t in range(0, self.horizon, 2):
                for delta in (-step, step):
                    cand = list(best_seq)
                    cand[t] = max(lo, min(hi, cand[t] + delta))
                    c = self._cost(self._simulate(y0, vy0, cand), target, cand)
                    if c < best_cost:
                        best_cost = c
                        best_seq = cand

        # Random local exploration around best_seq
        for _ in range(40):
            cand = [
                max(lo, min(hi, u + random.gauss(0.0, 45.0)))
                for u in best_seq
            ]
            c = self._cost(self._simulate(y0, vy0, cand), target, cand)
            if c < best_cost:
                best_cost = c
                best_seq = cand

        return best_seq

    # ------------------------------------------------------------------
    # Public interface (same signature as PIDController.calc_input)
    # ------------------------------------------------------------------
    def calc_input(
        self,
        set_point: float,
        process_var: float,
        velocity: float = 0.0,
        umin: float = -500.0,
        umax: float = 500.0,
    ) -> float:
        """Return the first control action from the optimised sequence.

        Args:
            set_point:   Target y position (gap centre).
            process_var: Current y position.
            velocity:    Current vertical velocity (vy).
            umin:        Minimum control value (passed to optimiser).
            umax:        Maximum control value (passed to optimiser).

        Returns:
            First element of the optimised input sequence.
        """
        # Warm-start: shift previous solution left and pad with zero.
        self._last_inputs = self._last_inputs[1:] + [0.0]

        # TODO (1.2): Call self._optimize and store the result.
        best_inputs = self._optimize(process_var, velocity, set_point, umin, umax)
        self._last_inputs = best_inputs

        return max(umin, min(umax, best_inputs[0]))


# ---------------------------------------------------------------------------
# Control signal (used by both automated controllers)
# ---------------------------------------------------------------------------
def calculate_control_signal(bird: Bird, pipe: Pipe, controller) -> float:
    """Calculate the control signal for the bird.

    Args:
        bird:       Current bird state.
        pipe:       Current pipe state.
        controller: Controller instance with a ``calc_input`` method.

    Returns:
        Control signal value.
    """
    # Only consider pipes that are ahead of the bird.
    if pipe.x + pipe.w < bird.x:
        return 0.0

    # Target: centre of the gap (world y coords).
    target_height = pipe.h + pipe.gap / 2

    # Anticipate overshoot by adjusting target with current velocity.
    velocity_offset = bird.vy * 0.2
    adjusted_target = target_height - velocity_offset

    current_height = bird.y + bird.h / 2
    distance_to_pipe = pipe.x - (bird.x + bird.w)

    # Scale control aggressiveness by proximity to the pipe.
    if distance_to_pipe <= -1:
        distance_factor = 1.5
    else:
        distance_factor = max(0.5, min(1.5, 1 + 1 / (distance_to_pipe + 1)))

    return (
        controller.calc_input(adjusted_target, current_height, bird.vy)
        * distance_factor
    )


FLAP_DECAY_TIME: float = 0.16  # seconds over which a human SPACE press decays

# ---------------------------------------------------------------------------
# 1.3  Human-in-the-Loop control signal
# ---------------------------------------------------------------------------
def calculate_control_signal_human(
    bird: Bird,
    pipe: Pipe,
    controller,
    human_flap: bool,
    alpha: float = 0.5,
    flap_boost: float = 0.0,
    umin: float = -500.0,
    umax: float = 500.0,
) -> float:
    """Blend the human's flap input with an automated controller's output.

    Combines:
      1. Shaped human flap input (smoothly decayed envelope + over-flap filtering).
      2. Automated controller output (PID or MPC).
      3. Adaptive autonomy weight ``effective_alpha`` that increases AI assistance when approaching a pipe, drifting off-center, or nearing screen bounds.

    Args:
        bird:        Current bird state.
        pipe:        Current pipe state.
        controller:  Automated controller (PID or MPC).
        human_flap:  True if the human pressed the flap key this frame.
        alpha:       Weight for the human input in [0, 1].
                     alpha=1 → pure human, alpha=0 → pure controller.
        flap_boost:  Remaining normalized flap decay in [0, 1].
        umin:        Minimum control acceleration.
        umax:        Maximum control acceleration.

    Returns:
        Tuple of ``(blended_control, effective_alpha)`` for actuation and HUD display.
    """
    base_alpha = max(0.0, min(1.0, alpha))
    boost = 1.0 if human_flap else max(0.0, min(1.0, flap_boost))

    # 1. Shape human acceleration command from the decayed flap envelope
    peak_human_accel = 380.0
    human_signal = peak_human_accel * boost

    # 2. Input filtering: attenuate upward human bursts if already high in the gap
    # and climbing fast to prevent ceiling/top-pipe overshoot.
    current_height = bird.y + bird.h / 2.0
    gap_center = pipe.h + pipe.gap / 2.0
    height_error = gap_center - current_height

    if human_signal > 0.0 and height_error < -pipe.gap * 0.2 and bird.vy > 20.0:
        human_signal *= 0.25

    # 3. Compute automated controller suggestion (PID or MPC)
    auto_signal = calculate_control_signal(bird, pipe, controller)

    # 4. Adaptive assistance: increase AI share (reduce effective_alpha) near
    # pipes, large tracking errors, or floor/ceiling boundaries.
    distance_to_pipe = max(0.0, pipe.x - (bird.x + bird.w))
    proximity_risk = max(0.0, min(1.0, 1.0 - distance_to_pipe / 180.0))
    error_risk = max(0.0, min(1.0, abs(height_error) / (pipe.gap * 0.6)))
    boundary_risk = 1.0 if (bird.y < 50.0 or bird.y > WINDOW_HEIGHT - 50.0) else 0.0

    # Up to 55% of the human's share can be temporarily yielded to AI in high-risk zones
    danger_factor = min(1.0, 0.45 * proximity_risk + 0.45 * error_risk + 0.5 * boundary_risk)
    effective_alpha = base_alpha * (1.0 - 0.55 * danger_factor)

    # 5. Blend and clamp
    blended = effective_alpha * human_signal + (1.0 - effective_alpha) * auto_signal
    blended_clamped = max(umin, min(umax, blended))
    return blended_clamped, effective_alpha


# ---------------------------------------------------------------------------
# Rendering helpers
# ---------------------------------------------------------------------------
def _world_to_screen_y(world_y: float) -> int:
    """Convert world y (0 = bottom) to pygame screen y (0 = top)."""
    return int(WINDOW_HEIGHT - world_y)


def draw_bird(surface: pygame.Surface, bird: Bird) -> None:
    screen_y = _world_to_screen_y(bird.y + bird.h)
    rect = pygame.Rect(int(bird.x), screen_y, int(bird.w), int(bird.h))
    pygame.draw.rect(surface, (0, 200, 0), rect)


def draw_pipe(surface: pygame.Surface, pipe: Pipe) -> None:
    # Bottom pipe: from y=0 (screen bottom) up to pipe.h (world)
    bottom_h = int(pipe.h)
    bottom_rect = pygame.Rect(
        int(pipe.x), WINDOW_HEIGHT - bottom_h, int(pipe.w), bottom_h
    )
    # Top pipe: from world y = pipe.h + pipe.gap to top of window
    top_world_start = pipe.h + pipe.gap
    top_h = int(WINDOW_HEIGHT - top_world_start)
    top_rect = pygame.Rect(int(pipe.x), 0, int(pipe.w), max(0, top_h))
    pygame.draw.rect(surface, (0, 150, 0), bottom_rect)
    pygame.draw.rect(surface, (0, 150, 0), top_rect)


# ---------------------------------------------------------------------------
# Main game loop
# ---------------------------------------------------------------------------
def main() -> None:
    pygame.init()
    screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
    pygame.display.set_caption("Flappy Bird — CS702 Asg 2")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont(None, 26)

    mode_idx = 0  # start in manual mode; cycle with M key
    mode = MODES[mode_idx]
    
    alpha = 0.6  # default base human weight for human_in_loop
    effective_alpha = alpha
    flap_timer = 0.0
    assist_backend = "pid"  # toggle between "pid" and "mpc" in human_in_loop with B

    pid = PIDController()
    mpc = MPCController()

    def reset() -> tuple[Bird, Pipe, int]:
        return Bird(), Pipe(), 0

    bird, pipe, score = reset()
    human_flap = False
    running = True

    while running:
        dt = clock.tick(FPS) / 1000.0
        flap_timer = max(0.0, flap_timer - dt)

        human_flap = False
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_r:
                    bird, pipe, score = reset()
                    pid.reset()
                elif event.key == pygame.K_m:
                    mode_idx = (mode_idx + 1) % len(MODES)
                    mode = MODES[mode_idx]
                    flap_timer = 0.0
                    pid.reset()
                    print(f"[mode] {mode}")
                elif event.key == pygame.K_b:
                    assist_backend = "mpc" if assist_backend == "pid" else "pid"
                    pid.reset()
                    print(f"[assist_backend] {assist_backend}")
                elif event.key == pygame.K_LEFTBRACKET:
                    alpha = round(max(0.0, alpha - 0.1), 2)
                    print(f"[alpha] {alpha:.1f}")
                elif event.key == pygame.K_RIGHTBRACKET:
                    alpha = round(min(1.0, alpha + 0.1), 2)
                    print(f"[alpha] {alpha:.1f}")
                elif pygame.K_0 <= event.key <= pygame.K_9:
                    alpha = (event.key - pygame.K_0) / 10.0
                    print(f"[alpha] {alpha:.1f}")
                elif event.key == pygame.K_SPACE:
                    if mode == "manual":
                        bird.vy = (
                            max(0.0, bird.vy) + FLAP_FORCE
                        )  # cancel downward momentum, then flap
                    elif mode == "human_in_loop":
                        human_flap = True
                        flap_timer = FLAP_DECAY_TIME

        # --- Compute control ---
        if mode == "manual":
            control = 0.0
        elif mode == "pid":
            control = calculate_control_signal(bird, pipe, pid)
        elif mode == "mpc":
            control = calculate_control_signal(bird, pipe, mpc)
        elif mode == "human_in_loop":
            # control = calculate_control_signal_human(bird, pipe, pid, human_flap)
            assist_ctrl = pid if assist_backend == "pid" else mpc
            flap_boost = flap_timer / FLAP_DECAY_TIME if FLAP_DECAY_TIME > 0 else 0.0
            control, effective_alpha = calculate_control_signal_human(
                bird,
                pipe,
                assist_ctrl,
                human_flap=human_flap,
                alpha=alpha,
                flap_boost=flap_boost,
            )
        else:
            control = 0.0

        # --- Update dynamics ---
        bird_motion(bird, control, dt)
        if pipe_motion(pipe, bird, dt):
            score += 1
            bird.vx += 5.0  # speed boost

        # --- Check game-over ---
        out_of_bounds = bird.y <= 0 or bird.y > WINDOW_HEIGHT * 1.5
        if check_collision(bird, pipe) or out_of_bounds:
            print(f"[game over] score={score}  mode={mode}")
            bird, pipe, score = reset()
            pid.reset()

        # --- Draw ---
        screen.fill(BG_COLOR)
        draw_pipe(screen, pipe)
        draw_bird(screen, bird)
        if mode == "human_in_loop":
            hud_text = (
                f"Score: {score}  Mode: {mode} ({assist_backend})  "
                f"alpha: {alpha:.1f} (eff: {effective_alpha:.2f})  "
                f"\n[M=mode B=backend [1-9]=alpha SPACE=flap R=reset]"
            )
        else:
            hud_text = f"Score: {score}    Mode: {mode}    (M=cycle  R=reset  SPACE=flap  ESC=quit)"
        
        hud = font.render(
            hud_text,
            True,
            (0, 0, 0),
        )
        screen.blit(hud, (10, 10))
        pygame.display.flip()

    pygame.quit()


if __name__ == "__main__":
    main()

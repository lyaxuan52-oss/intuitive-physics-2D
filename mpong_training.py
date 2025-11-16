import math
import os
import sys
import random
from dataclasses import dataclass
from datetime import datetime
from typing import List, Tuple, Optional

import pygame
import pandas as pd
import tkinter as tk
from tkinter import simpledialog, messagebox


# -----------------------------------------------------------------------------
# Utility helpers
# -----------------------------------------------------------------------------

def init_console_encoding() -> None:
    """Enable ANSI escape handling on Windows terminals."""
    if sys.platform.startswith("win"):
        try:
            import ctypes

            kernel32 = ctypes.windll.kernel32
            handle = kernel32.GetStdHandle(-11)  # STD_OUTPUT_HANDLE
            mode = ctypes.c_ulong()
            kernel32.GetConsoleMode(handle, ctypes.byref(mode))
            kernel32.SetConsoleMode(handle, mode.value | 0x0004)  # ENABLE_VIRTUAL_TERMINAL_PROCESSING
        except Exception:
            pass


def get_font(size: int = 36) -> pygame.font.Font:
    pygame.font.init()
    return pygame.font.Font(None, size)


# -----------------------------------------------------------------------------
# Data classes
# -----------------------------------------------------------------------------

@dataclass
class TrialCondition:
    """Initial state plus precomputed trajectory."""
    x0_m: float
    y0_m: float
    vx_mps: float
    vy_mps: float
    path: List[Tuple[float, float, float]]
    duration: float
    final_y_m: float
    bounce_count: int


@dataclass
class TrialResult:
    """Summary for a single trial."""
    trial_index: int
    gravity_multiplier: float
    gravity_mps2: float
    x0_m: float
    y0_m: float
    vx_mps: float
    vy_mps: float
    speed_mps: float
    actual_y_m: float
    actual_y_px: float
    predicted_y_px: Optional[float]
    error_px: Optional[float]
    error_deg: Optional[float]
    response_time: Optional[float]


@dataclass
class ParticipantInfo:
    participant_id: str
    gender: str
    age: str
    experience: str
    total_trials: int
    show_feedback: bool
    gravity_multiplier: float


@dataclass
class ExperimentConfig:
    screen_size: Tuple[int, int] = (1600, 900)
    frame_rate: int = 60
    physics_step: float = 1.0 / 240.0

    base_gravity_mps2: float = 9.81  # Real Earth gravity in m/s²
    gravity_options: Tuple[float, float, float] = (0.5, 1.0, 2.0)

    world_width_m: float = 1.4
    ball_radius_m: float = 0.012  # ≈6 px

    launch_x_ratio: Tuple[float, float] = (0.0, 0.02)
    launch_y_ratio: Tuple[float, float] = (0.35, 0.65)

    restitution_coefficient: float = 0.75

    feedback_duration: float = 1.4
    data_dir: str = "data"
    subject_id: str = "training"


# -----------------------------------------------------------------------------
# Core experiment class
# -----------------------------------------------------------------------------

class MPongTrainingExperiment:
    def __init__(self, config: ExperimentConfig):
        self.config = config
        os.makedirs(self.config.data_dir, exist_ok=True)
        self.data_path = self.config.data_dir

        self.participant_info: Optional[ParticipantInfo] = None
        self.trial_pool: List[TrialCondition] = []
        self.results: List[TrialResult] = []

        self.screen: Optional[pygame.Surface] = None
        self.clock: Optional[pygame.time.Clock] = None
        self.font_large: Optional[pygame.font.Font] = None
        self.font_medium: Optional[pygame.font.Font] = None
        self.font_small: Optional[pygame.font.Font] = None

        self.fixation_duration = 1.0
        self.auto_launch_delay = 1.0
        self.max_bounces = 2
        self.max_duration = 1.8

        self.ppm = 1.0
        self.world_width_m = self.config.world_width_m
        self.world_height_m = 1.0
        self.target_x_px = 0
        self.target_x_m = 0.0
        self.ball_radius_px = 5

        self.first_trial_requires_space = True

    # ------------------------------------------------------------------#
    # Participant info                                                   #
    # ------------------------------------------------------------------#

    @staticmethod
    def _ask_string(root: tk.Tk, title: str, prompt: str, initialvalue: str = "") -> str:
        while True:
            value = simpledialog.askstring(title, prompt, initialvalue=initialvalue, parent=root)
            if value is None:
                raise SystemExit("User cancelled input.")
            value = value.strip()
            if value:
                return value
            messagebox.showwarning(title, "Input cannot be empty.", parent=root)

    def _ask_gravity(self, root: tk.Tk) -> float:
        options = self.config.gravity_options
        instructions = "\n".join(
            (
                "Choose gravity condition for the entire session:",
                f"1. {options[0]} g",
                f"2. {options[1]} g",
                f"3. {options[2]} g",
            )
        )
        while True:
            choice = simpledialog.askinteger("Gravity Selection", instructions, parent=root, minvalue=1, maxvalue=3)
            if choice is None:
                raise SystemExit("User cancelled gravity selection.")
            if 1 <= choice <= len(options):
                return options[choice - 1]

    def collect_participant_info(self) -> ParticipantInfo:
        root = tk.Tk()
        root.withdraw()

        pid = self._ask_string(root, "Participant Info", "Participant ID:", "P001")
        gravity_multiplier = self._ask_gravity(root)

        root.destroy()

        return ParticipantInfo(
            participant_id=pid,
            gender="",
            age="",
            experience="",
            total_trials=800,
            show_feedback=True,
            gravity_multiplier=gravity_multiplier,
        )

    # ------------------------------------------------------------------#
    # Pygame init & drawing helpers                                     #
    # ------------------------------------------------------------------#

    def _init_pygame(self) -> None:
        print("Initializing pygame…")
        os.environ["SDL_VIDEO_VSYNC"] = "1"
        pygame.init()
        self.screen = pygame.display.set_mode(
            self.config.screen_size,
            pygame.HWSURFACE | pygame.DOUBLEBUF,
        )
        pygame.display.set_caption("M-Pong Training")
        self.clock = pygame.time.Clock()
        self.font_large = get_font(40)
        self.font_medium = get_font(30)
        self.font_small = get_font(24)

        self.width, self.height = self.config.screen_size
        self.deg_to_px = self.width / 20.0

        self.ppm = self.width / self.config.world_width_m
        self.world_width_m = self.config.world_width_m
        self.world_height_m = self.height / self.ppm

        self.ball_radius_px = max(3, int(self.config.ball_radius_m * self.ppm))
        self.target_x_px = self.width
        self.target_x_m = self.target_x_px / self.ppm

        self.colors = {
            "background": (0, 0, 0),
            "ball": (255, 255, 255),
            "path": (120, 170, 255),
            "text": (240, 240, 240),
            "prediction": (255, 0, 0),
            "fixation": (255, 255, 255),
            "target_line": (0, 200, 0),
            "occluder": (120, 120, 120),
        }

    def _draw_gravity_label(self) -> None:
        gravity_text = f"g = {self.participant_info.gravity_multiplier:.1f}"
        text_surface = self.font_medium.render(gravity_text, True, self.colors["text"])
        rect = text_surface.get_rect(center=(self.width // 2, 30))
        self.screen.blit(text_surface, rect)

    def _draw_target_line(self) -> None:
        line_width = 50
        start_x = self.target_x_px - line_width
        if start_x < 0:
            start_x = 0
        pygame.draw.rect(
            self.screen,
            self.colors["target_line"],
            (start_x, 0, self.width - start_x, self.height),
        )

    def _show_fixation(self, duration: float) -> None:
        elapsed = 0.0
        while elapsed < duration:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    sys.exit()

            self.screen.fill(self.colors["background"])
            self._draw_gravity_label()
            self._draw_target_line()
            center = (self.width // 2, self.height // 2)
            size = 18
            pygame.draw.line(
                self.screen,
                self.colors["fixation"],
                (center[0] - size, center[1]),
                (center[0] + size, center[1]),
                3,
            )
            pygame.draw.line(
                self.screen,
                self.colors["fixation"],
                (center[0], center[1] - size),
                (center[0], center[1] + size),
                3,
            )
            pygame.display.flip()
            elapsed += self.clock.tick(self.config.frame_rate) / 1000.0

    def _draw_ready_screen(self, trial_index: int, position_px: Tuple[int, int]) -> None:
        self.screen.fill(self.colors["background"])
        self._draw_target_line()
        pygame.draw.circle(self.screen, self.colors["ball"], position_px, self.ball_radius_px)
        self._draw_gravity_label()
        self._draw_trial_counter(trial_index)
        prompt = "Press SPACE to launch the ball"
        prompt_surface = self.font_medium.render(prompt, True, self.colors["text"])
        self.screen.blit(prompt_surface, prompt_surface.get_rect(center=(self.width // 2, self.height - 60)))
        pygame.display.flip()

    def _draw_auto_ready_screen(self, trial_index: int, position_px: Tuple[int, int], timer: float) -> None:
        self.screen.fill(self.colors["background"])
        self._draw_target_line()
        pygame.draw.circle(self.screen, self.colors["ball"], position_px, self.ball_radius_px)
        self._draw_gravity_label()
        self._draw_trial_counter(trial_index)
        prompt = f"Launching in {max(0.0, timer):.1f} s"
        prompt_surface = self.font_medium.render(prompt, True, self.colors["text"])
        self.screen.blit(prompt_surface, prompt_surface.get_rect(center=(self.width // 2, self.height - 60)))
        pygame.display.flip()

    def _draw_motion_frame(self, trial_index: int, ball_pos_px: Tuple[int, int], waiting_for_click: bool) -> None:
        self.screen.fill(self.colors["background"])
        self._draw_target_line()
        pygame.draw.circle(self.screen, self.colors["ball"], ball_pos_px, self.ball_radius_px)
        self._draw_gravity_label()
        self._draw_trial_counter(trial_index)
        prompt = "Click once to predict the landing point." if waiting_for_click else "Prediction recorded."
        prompt_surface = self.font_small.render(prompt, True, self.colors["text"])
        self.screen.blit(prompt_surface, prompt_surface.get_rect(center=(self.width // 2, self.height - 40)))
        pygame.display.flip()

    def _draw_feedback_frame(
        self,
        trial_index: int,
        path: List[Tuple[float, float, float]],
        predicted_y_px: Optional[float],
    ) -> None:
        self.screen.fill(self.colors["background"])
        self._draw_target_line()
        self._draw_path(path)
        final_px = (int(path[-1][1] * self.ppm), int(path[-1][2] * self.ppm))
        pygame.draw.circle(self.screen, self.colors["ball"], final_px, self.ball_radius_px)
        if predicted_y_px is not None:
            self._draw_prediction_marker(predicted_y_px)
        self._draw_gravity_label()
        self._draw_trial_counter(trial_index)
        hint = self.font_small.render("Next trial will start shortly. Press ESC to quit.", True, self.colors["text"])
        self.screen.blit(hint, (20, self.height - 40))
        pygame.display.flip()

    def _draw_path(self, path: List[Tuple[float, float, float]]) -> None:
        if len(path) < 2:
            return
        points = [(int(x * self.ppm), int(y * self.ppm)) for _, x, y in path]
        pygame.draw.lines(self.screen, self.colors["path"], False, points, 2)

    def _draw_prediction_marker(self, y_px: float) -> None:
        # 左移一点，让点击标记更靠左显示（相对终点线）
        x = self.target_x_px - 10  # 左移 10px，可按需微调
        y = int(y_px)
        radius = 8  # 红色圆点半径，可按需微调

        # 红色实心圆作为点击标记
        pygame.draw.circle(self.screen, self.colors["prediction"], (int(x), y), radius)

    def _draw_trial_counter(self, trial_index: int) -> None:
        text = self.font_small.render(
            f"Trial {trial_index + 1}/{self.participant_info.total_trials}", True, self.colors["text"]
        )
        self.screen.blit(text, (20, 20))

    def _draw_break_screen(self, completed_trials: int) -> None:
        self.screen.fill(self.colors["background"])
        title = self.font_large.render("Break Time", True, self.colors["text"])
        progress = self.font_medium.render(
            f"Completed {completed_trials}/{self.participant_info.total_trials} trials", True, self.colors["text"]
        )
        prompt = self.font_medium.render("Press Space to continue | ESC to quit", True, self.colors["text"])

        self.screen.blit(title, title.get_rect(center=(self.width // 2, self.height // 2 - 80)))
        self.screen.blit(progress, progress.get_rect(center=(self.width // 2, self.height // 2)))
        self.screen.blit(prompt, prompt.get_rect(center=(self.width // 2, self.height // 2 + 80)))
        pygame.display.flip()

    # ------------------------------------------------------------------#
    # Trajectory generation with realistic physics                       #
    # ------------------------------------------------------------------#

    def _simulate_condition(
        self,
        x0_m: float,
        y0_m: float,
        vx_mps: float,
        vy_mps: float,
        gravity_multiplier: float,
    ) -> Optional[Tuple[List[Tuple[float, float, float]], float, float, int]]:
        dt = self.config.physics_step
        gravity = gravity_multiplier * self.config.base_gravity_mps2
        radius = self.config.ball_radius_m
        restitution = self.config.restitution_coefficient

        x = x0_m
        y = y0_m
        vx = vx_mps
        vy = vy_mps

        time_cursor = 0.0
        max_time = 5.0
        path: List[Tuple[float, float, float]] = []
        bounce_count = 0

        top_boundary = radius
        bottom_boundary = self.world_height_m - radius

        while time_cursor <= max_time:
            path.append((time_cursor, x, y))

            if x >= self.target_x_m:
                break

            vy += gravity * dt

            x_new = x + vx * dt
            y_new = y + vy * dt

            if y_new <= top_boundary:
                penetration = top_boundary - y_new
                y_new = top_boundary + penetration
                vy = abs(vy) * restitution
                bounce_count += 1
            elif y_new >= bottom_boundary:
                penetration = y_new - bottom_boundary
                y_new = bottom_boundary - penetration
                vy = -abs(vy) * restitution
                bounce_count += 1

            x = x_new
            y = y_new
            time_cursor += dt

            if bounce_count > self.max_bounces or time_cursor > self.max_duration:
                return None

            if abs(vy) < 0.01 and (y <= top_boundary + 0.01 or y >= bottom_boundary - 0.01):
                break

        if not path or path[-1][1] < self.target_x_m:
            return None

        if path[-1][1] != self.target_x_m and len(path) >= 2:
            t1, x1, y1 = path[-2]
            t2, x2, y2 = path[-1]
            if abs(x2 - x1) > 1e-6:
                ratio = (self.target_x_m - x1) / (x2 - x1)
                y_interp = y1 + ratio * (y2 - y1)
                t_interp = t1 + ratio * (t2 - t1)
                path[-1] = (t_interp, self.target_x_m, y_interp)
            else:
                path[-1] = (path[-1][0], self.target_x_m, path[-1][2])

        duration = path[-1][0]
        final_y_m = path[-1][2]
        return path, duration, final_y_m, bounce_count

    def _generate_conditions(self, total_trials: int) -> List[TrialCondition]:
        print("Generating trial conditions...")
        conditions: List[TrialCondition] = []
        gravity_multiplier = self.participant_info.gravity_multiplier

        if gravity_multiplier <= 0.6:
            vx_min, vx_max = 1.0, 1.7
            vy_min, vy_max = 0.0, 1.2
        elif gravity_multiplier <= 1.1:
            vx_min, vx_max = 1.2, 2.2
            vy_min, vy_max = 0.0, 1.4
        else:
            vx_min, vx_max = 1.2, 2.0
            vy_min, vy_max = 0.0, 1.6

        y0_px_min = 100
        y0_px_max = 450

        attempts = 0
        max_attempts = total_trials * 500
        last_progress = 0

        while len(conditions) < total_trials:
            attempts += 1

            if len(conditions) > last_progress + 50:
                print(f"Generated {len(conditions)}/{total_trials} conditions...")
                last_progress = len(conditions)

            if attempts > max_attempts:
                print(f"Warning: Only generated {len(conditions)}/{total_trials} conditions after {attempts} attempts.")
                print("Reusing existing conditions to fill remaining slots...")
                while len(conditions) < total_trials:
                    if conditions:
                        conditions.append(random.choice(conditions))
                    else:
                        raise RuntimeError("Failed to generate any valid trajectories. Check physics parameters.")
                break

            x0 = random.uniform(
                self.config.launch_x_ratio[0] * self.world_width_m,
                self.config.launch_x_ratio[1] * self.world_width_m,
            )

            y0_px = random.uniform(y0_px_min, y0_px_max)
            y0 = y0_px / self.ppm

            vx = random.uniform(vx_min, vx_max)
            vy = random.uniform(vy_min, vy_max)

            sim = self._simulate_condition(x0, y0, vx, vy, gravity_multiplier)
            if sim is None:
                continue

            path, duration, final_y, bounce_count = sim

            if bounce_count <= 2:
                conditions.append(
                    TrialCondition(
                        x0_m=x0,
                        y0_m=y0,
                        vx_mps=vx,
                        vy_mps=vy,
                        path=path,
                        duration=duration,
                        final_y_m=final_y,
                        bounce_count=bounce_count,
                    )
                )

        print(f"Successfully generated {len(conditions)} conditions.")
        random.shuffle(conditions)
        return conditions

    # ------------------------------------------------------------------#
    # Break handling                                                    #
    # ------------------------------------------------------------------#

    def _show_break_screen(self, completed_trials: int) -> bool:
        self._draw_break_screen(completed_trials)
        while True:
            event = pygame.event.wait()
            if event.type == pygame.QUIT:
                return False
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    return False
                if event.key == pygame.K_SPACE:
                    return True

    # ------------------------------------------------------------------#
    # Trial execution                                                   #
    # ------------------------------------------------------------------#

    def run_trial(self, trial_index: int, condition: TrialCondition) -> bool:
        path = condition.path
        duration = condition.duration
        final_y_m = condition.final_y_m

        start_px = (int(path[0][1] * self.ppm), int(path[0][2] * self.ppm))

        self._show_fixation(self.fixation_duration)

        if self.first_trial_requires_space:
            stage = "ready"
            self.first_trial_requires_space = False
        else:
            stage = "auto_delay"
            auto_timer = self.auto_launch_delay

        elapsed = 0.0
        prediction_y_px: Optional[float] = None
        prediction_x_px: Optional[float] = None
        response_time: Optional[float] = None
        feedback_elapsed = 0.0

        gravity_multiplier = self.participant_info.gravity_multiplier
        gravity_mps2 = gravity_multiplier * self.config.base_gravity_mps2

        while True:
            dt = self.clock.tick(self.config.frame_rate) / 1000.0

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return False
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        return False
                    if stage == "ready" and event.key == pygame.K_SPACE:
                        stage = "motion"
                        elapsed = 0.0
                if (
                    event.type == pygame.MOUSEBUTTONDOWN
                    and event.button == 1
                    and stage not in {"ready", "auto_delay"}
                    and prediction_y_px is None
                ):
                    prediction_x_px = float(event.pos[0])
                    prediction_y_px = float(event.pos[1])
                    prediction_y_px = max(self.ball_radius_px, min(self.height - self.ball_radius_px, prediction_y_px))
                    response_time = elapsed if stage == "motion" else duration
                    stage = "feedback"

            if stage == "ready":
                self._draw_ready_screen(trial_index, start_px)
                continue

            if stage == "auto_delay":
                auto_timer -= dt
                self._draw_auto_ready_screen(trial_index, start_px, auto_timer)
                if auto_timer <= 0.0:
                    stage = "motion"
                    elapsed = 0.0
                continue

            if stage == "motion":
                elapsed = min(elapsed + dt, duration)
                idx = min(int(elapsed / self.config.physics_step), len(path) - 1)
                _, x_m, y_m = path[idx]
                ball_pos_px = (int(x_m * self.ppm), int(y_m * self.ppm))
                self._draw_motion_frame(trial_index, ball_pos_px, waiting_for_click=True)
                if elapsed >= duration - 1e-6 and prediction_y_px is None:
                    stage = "await_click"
                continue

            if stage == "await_click":
                final_px = (int(path[-1][1] * self.ppm), int(path[-1][2] * self.ppm))
                self._draw_motion_frame(trial_index, final_px, waiting_for_click=True)
                continue

            if stage == "feedback" and prediction_y_px is not None:
                actual_x_px = self.target_x_px
                actual_y_px = final_y_m * self.ppm
                actual_time = duration

                feedback_elapsed += dt
                self._draw_feedback_frame(trial_index, path, prediction_y_px)

                if feedback_elapsed >= self.config.feedback_duration:
                    self.results.append(
                        TrialResult(
                            trial_index=trial_index + 1,
                            gravity_multiplier=gravity_multiplier,
                            gravity_mps2=gravity_mps2,
                            x0_m=condition.x0_m,
                            y0_m=condition.y0_m,
                            vx_mps=condition.vx_mps,
                            vy_mps=condition.vy_mps,
                            speed_mps=math.hypot(condition.vx_mps, condition.vy_mps),
                            actual_y_m=final_y_m,
                            actual_y_px=actual_y_px,
                            predicted_y_px=prediction_y_px,
                            error_px=abs(prediction_y_px - actual_y_px) if prediction_y_px is not None else None,
                            error_deg=None,
                            response_time=response_time,
                        )
                    )
                    self.results[-1].actual_x_px = actual_x_px
                    self.results[-1].predicted_x_px = prediction_x_px
                    self.results[-1].actual_time = actual_time
                    self.results[-1].predicted_time = response_time
                    return True

    # ------------------------------------------------------------------#
    # Main loop & persistence                                           #
    # ------------------------------------------------------------------#

    def run(self) -> None:
        self.participant_info = self.collect_participant_info()
        self._init_pygame()
        self.trial_pool = self._generate_conditions(self.participant_info.total_trials)

        print("M-Pong training experiment started.")
        print(f"Gravity condition fixed at {self.participant_info.gravity_multiplier:.1f} g.")
        print(f"Restitution coefficient: {self.config.restitution_coefficient:.2f}")
        print(f"Generated {len(self.trial_pool)} valid conditions.")

        for trial_index, condition in enumerate(self.trial_pool):
            keep_running = self.run_trial(trial_index, condition)
            if not keep_running:
                print("Experiment terminated by user.")
                break

            completed = trial_index + 1
            if completed % 200 == 0 and completed < self.participant_info.total_trials:
                if not self._show_break_screen(completed):
                    print("Experiment terminated during break.")
                    break

        self._save_results()
        pygame.quit()

    def _save_results(self) -> None:
        if not self.results:
            print("No results recorded.")
            return

        rows = []
        for r in self.results:
            rows.append(
                {
                    "participant_id": self.participant_info.participant_id,
                    "trial_index": r.trial_index,
                    "actual_x": getattr(r, 'actual_x_px', None),
                    "actual_y": getattr(r, 'actual_y_px', None),
                    "predicted_x": getattr(r, 'predicted_x_px', None),
                    "predicted_y": getattr(r, 'predicted_y_px', None),
                    "actual_time": getattr(r, 'actual_time', None),
                    "predicted_time": getattr(r, 'predicted_time', None),
                }
            )

        df = pd.DataFrame(rows)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{self.config.subject_id}_{timestamp}_training.csv"
        filepath = os.path.join(self.data_path, filename)
        df.to_csv(filepath, index=False, encoding="utf-8-sig")
        print(f"Results saved to {filepath}")


# -----------------------------------------------------------------------------
# Entry point
# -----------------------------------------------------------------------------

def main() -> None:
    init_console_encoding()
    config = ExperimentConfig()
    experiment = MPongTrainingExperiment(config)
    try:
        experiment.run()
    except SystemExit as exc:
        print(exc)
    except Exception as exc:
        pygame.quit()
        print(f"Error: {exc}")
        raise


if __name__ == "__main__":
    main()
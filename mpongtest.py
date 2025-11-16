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
    occlusion: bool
    x0_m: float
    y0_m: float
    vx_mps: float
    vy_mps: float
    speed_mps: float
    actual_y_m: float
    actual_y_px: float
    predicted_y_px: Optional[float]
    predicted_x_px: Optional[float]
    actual_time: float
    predicted_time: Optional[float]


@dataclass
class ParticipantInfo:
    participant_id: str
    gender: str
    age: str
    experience: str
    use_occlusion: bool


@dataclass
class ExperimentConfig:
    screen_size: Tuple[int, int] = (1600, 900)  # 屏幕尺寸 1600x900
    frame_rate: int = 60
    physics_step: float = 1.0 / 240.0

    base_gravity_mps2: float = 9.81  # Real Earth gravity in m/s²
    gravity_conditions: Tuple[float, float, float] = (0.5, 1.0, 2.0)
    trials_per_condition: int = 100
    total_trials: int = 300

    world_width_m: float = 1.4
    ball_radius_m: float = 0.012  # ≈6 px

    launch_x_ratio: Tuple[float, float] = (0.0, 0.02)  # 从最左边发射
    launch_y_ratio: Tuple[float, float] = (0.35, 0.65)

    restitution_coefficient: float = 0.75  # Energy loss on bounce (0.75 = 75% retained)
    occlusion_ratio: float = 0.4  # Last 40% of trajectory is occluded

    feedback_duration: float = 1.4
    data_dir: str = "data"
    subject_id: str = "test"


# -----------------------------------------------------------------------------
# Core experiment class
# -----------------------------------------------------------------------------

class MPongTestExperiment:
    def __init__(self, config: ExperimentConfig):
        self.config = config
        os.makedirs(self.config.data_dir, exist_ok=True)
        self.data_path = self.config.data_dir

        self.participant_info: Optional[ParticipantInfo] = None
        self.trial_pool: List[Tuple[float, TrialCondition]] = []  # (gravity, condition)
        self.results: List[TrialResult] = []

        self.screen: Optional[pygame.Surface] = None
        self.clock: Optional[pygame.time.Clock] = None
        self.font_large: Optional[pygame.font.Font] = None
        self.font_medium: Optional[pygame.font.Font] = None
        self.font_small: Optional[pygame.font.Font] = None

        # Task parameters
        self.fixation_duration = 1.0
        self.auto_launch_delay = 1.0
        self.max_bounces = 2
        self.max_duration = 1.8

        # Derived values (filled in after pygame init)
        self.ppm = 1.0
        self.world_width_m = self.config.world_width_m
        self.world_height_m = 1.0
        self.target_x_px = 0
        self.target_x_m = 0.0
        self.ball_radius_px = 5

        # State flags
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

    def _ask_yesno(self, root: tk.Tk, title: str, prompt: str) -> bool:
        result = messagebox.askyesno(title, prompt, parent=root)
        if result is None:
            raise SystemExit("User cancelled input.")
        return result

    def collect_participant_info(self) -> ParticipantInfo:
        root = tk.Tk()
        root.withdraw()

        pid = self._ask_string(root, "Participant Info", "Participant ID:", "P001")
        gender = self._ask_string(root, "Participant Info", "Gender:", "")
        age = self._ask_string(root, "Participant Info", "Age:", "")
        experience = self._ask_string(root, "Participant Info", "Ball sports experience:", "")

        use_occlusion = self._ask_yesno(
            root,
            "Occlusion Setting",
            "Do you want to use occlusion? (Last 40% of trajectory will be hidden)\n\nYes = Use occlusion\nNo = No occlusion"
        )

        root.destroy()

        return ParticipantInfo(
            participant_id=pid,
            gender=gender,
            age=age,
            experience=experience,
            use_occlusion=use_occlusion,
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
        pygame.display.set_caption("M-Pong Test")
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
        # Target line position: at the right edge of screen
        self.target_x_px = self.width
        self.target_x_m = self.target_x_px / self.ppm

        # Sync colors with training: ball white, target green, click red, occluder gray
        self.colors = {
            "background": (0, 0, 0),
            "ball": (255, 255, 255),
            "path": (120, 170, 255),
            "text": (240, 240, 240),
            "prediction": (255, 0, 0),       # 红色点击
            "fixation": (255, 255, 255),
            "target_line": (0, 200, 0),      # 绿色终点线
            "occluder": (128, 128, 128),     # 灰色遮挡
        }

    def _draw_gravity_label(self, gravity_multiplier: float) -> None:
        """Draw gravity information at top center of screen."""
        gravity_text = f"g = {gravity_multiplier:.1f}"
        text_surface = self.font_medium.render(gravity_text, True, self.colors["text"])
        rect = text_surface.get_rect(center=(self.width // 2, 30))
        self.screen.blit(text_surface, rect)

    def _draw_target_line(self) -> None:
        """Draw target line - extends to right edge of screen as a thick rectangle, wider for easier clicking."""
        line_width = 50  # 宽点击区，与训练一致
        start_x = self.target_x_px - line_width
        if start_x < 0:
            start_x = 0
        pygame.draw.rect(
            self.screen,
            self.colors["target_line"],
            (start_x, 0, self.width - start_x, self.height)
        )

    def _draw_occluder(self, path: List[Tuple[float, float, float]]) -> None:
        """Draw occlusion rectangle covering last 40% of trajectory. Always visible when occlusion is enabled."""
        if not self.participant_info or not self.participant_info.use_occlusion:
            return
        if not path:
            return

        total_duration = path[-1][0]
        occlusion_start_time = total_duration * (1.0 - self.config.occlusion_ratio)

        # Find occlusion start position in path
        occlusion_start_x = None
        for t, x, y in path:
            if t >= occlusion_start_time:
                occlusion_start_x = x
                break

        if occlusion_start_x is not None:
            occluder_start_x_px = int(occlusion_start_x * self.ppm)

            # Stop before the target line to keep it visible
            occluder_width = self.target_x_px - occluder_start_x_px - 50
            if occluder_width > 0:
                pygame.draw.rect(
                    self.screen,
                    self.colors["occluder"],
                    (occluder_start_x_px, 0, occluder_width, self.height)
                )

    def _show_fixation(self, duration: float, gravity_multiplier: float,
                       path: Optional[List[Tuple[float, float, float]]] = None) -> None:
        elapsed = 0.0
        while elapsed < duration:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    sys.exit()

            self.screen.fill(self.colors["background"])
            if path and self.participant_info and self.participant_info.use_occlusion:
                self._draw_occluder(path)  # 遮挡一直显示
            self._draw_gravity_label(gravity_multiplier)
            self._draw_target_line()
            center = (self.width // 2, self.height // 2)
            size = 18
            pygame.draw.line(self.screen, self.colors["fixation"], (center[0] - size, center[1]), (center[0] + size, center[1]), 3)
            pygame.draw.line(self.screen, self.colors["fixation"], (center[0], center[1] - size), (center[0], center[1] + size), 3)
            pygame.display.flip()
            elapsed += self.clock.tick(self.config.frame_rate) / 1000.0

    def _draw_ready_screen(self, trial_index: int, position_px: Tuple[int, int], gravity_multiplier: float,
                           path: Optional[List[Tuple[float, float, float]]] = None) -> None:
        self.screen.fill(self.colors["background"])
        if path and self.participant_info and self.participant_info.use_occlusion:
            self._draw_occluder(path)  # 遮挡一直显示
        self._draw_target_line()
        pygame.draw.circle(self.screen, self.colors["ball"], position_px, self.ball_radius_px)
        self._draw_gravity_label(gravity_multiplier)
        self._draw_trial_counter(trial_index)
        prompt = "Press SPACE to launch the ball"
        prompt_surface = self.font_medium.render(prompt, True, self.colors["text"])
        self.screen.blit(prompt_surface, prompt_surface.get_rect(center=(self.width // 2, self.height - 60)))
        pygame.display.flip()

    def _draw_auto_ready_screen(self, trial_index: int, position_px: Tuple[int, int], timer: float,
                                gravity_multiplier: float,
                                path: Optional[List[Tuple[float, float, float]]] = None) -> None:
        self.screen.fill(self.colors["background"])
        if path and self.participant_info and self.participant_info.use_occlusion:
            self._draw_occluder(path)  # 遮挡一直显示
        self._draw_target_line()
        pygame.draw.circle(self.screen, self.colors["ball"], position_px, self.ball_radius_px)
        self._draw_gravity_label(gravity_multiplier)
        self._draw_trial_counter(trial_index)
        prompt = f"Launching in {max(0.0, timer):.1f} s"
        prompt_surface = self.font_medium.render(prompt, True, self.colors["text"])
        self.screen.blit(prompt_surface, prompt_surface.get_rect(center=(self.width // 2, self.height - 60)))
        pygame.display.flip()

    def _draw_motion_frame(
            self,
            trial_index: int,
            ball_pos_px: Tuple[int, int],
            waiting_for_click: bool,
            gravity_multiplier: float,
            path: List[Tuple[float, float, float]],
            elapsed: float,
            occlusion: bool
    ) -> None:
        self.screen.fill(self.colors["background"])

        # Draw occluder if enabled (always visible)
        if occlusion:
            self._draw_occluder(path)

        # Draw target line before ball so ball appears on top
        self._draw_target_line()

        # Draw ball visibility rules
        ball_x_px = ball_pos_px[0]
        if occlusion and path:
            total_duration = path[-1][0]
            occlusion_start_time = total_duration * (1.0 - self.config.occlusion_ratio)
            if elapsed <= occlusion_start_time:
                pygame.draw.circle(self.screen, self.colors["ball"], ball_pos_px, self.ball_radius_px)
        else:
            # Non-occlusion: hide ball in last 50 px before the target area
            if ball_x_px < self.target_x_px - 50:
                pygame.draw.circle(self.screen, self.colors["ball"], ball_pos_px, self.ball_radius_px)

        self._draw_gravity_label(gravity_multiplier)
        self._draw_trial_counter(trial_index)
        prompt = "Click once to predict the landing point." if waiting_for_click else "Prediction recorded."
        prompt_surface = self.font_small.render(prompt, True, self.colors["text"])
        self.screen.blit(prompt_surface, prompt_surface.get_rect(center=(self.width // 2, self.height - 40)))
        pygame.display.flip()

    def _draw_click_marker(self, x_px: float, y_px: float, gravity_multiplier: float, trial_index: int,
                           path: Optional[List[Tuple[float, float, float]]] = None) -> None:
        """Show clicked position briefly as a red circle, slightly left-shifted."""
        self.screen.fill(self.colors["background"])
        if path and self.participant_info and self.participant_info.use_occlusion:
            self._draw_occluder(path)  # 遮挡一直显示
        self._draw_target_line()
        self._draw_gravity_label(gravity_multiplier)
        self._draw_trial_counter(trial_index)

        # Draw red circle marker, shift a bit to the left to avoid overlapping the line
        x = int(x_px) - 10
        y = int(y_px)
        radius = 8
        pygame.draw.circle(self.screen, self.colors["prediction"], (x, y), radius)

        pygame.display.flip()

    def _draw_trial_counter(self, trial_index: int) -> None:
        text = self.font_small.render(
            f"Trial {trial_index + 1}/{self.config.total_trials}", True, self.colors["text"]
        )
        self.screen.blit(text, (20, 20))

    def _draw_break_screen(self, completed_trials: int, next_gravity: float) -> None:
        self.screen.fill(self.colors["background"])
        title = self.font_large.render("Break Time", True, self.colors["text"])
        progress = self.font_medium.render(
            f"Completed {completed_trials}/{self.config.total_trials} trials", True, self.colors["text"]
        )
        next_gravity_text = self.font_medium.render(
            f"Next condition: g = {next_gravity:.1f}", True, self.colors["text"]
        )
        prompt = self.font_medium.render("Press Space to continue | ESC to quit", True, self.colors["text"])

        self.screen.blit(title, title.get_rect(center=(self.width // 2, self.height // 2 - 120)))
        self.screen.blit(progress, progress.get_rect(center=(self.width // 2, self.height // 2 - 60)))
        self.screen.blit(next_gravity_text, next_gravity_text.get_rect(center=(self.width // 2, self.height // 2)))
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

    def _generate_conditions(self, gravity_multiplier: float, n_trials: int) -> List[TrialCondition]:
        print(f"Generating {n_trials} trial conditions for g={gravity_multiplier:.1f}...")
        conditions: List[TrialCondition] = []

        # 同步训练版的速度范围设置（2g 水平速度整体下调），垂直速度仅向上
        if gravity_multiplier <= 0.6:
            vx_min, vx_max = 1.0, 1.7
            vy_min, vy_max = 0.0, 1.2
        elif gravity_multiplier <= 1.1:
            vx_min, vx_max = 1.2, 2.2
            vy_min, vy_max = 0.0, 1.4
        else:
            vx_min, vx_max = 1.2, 2.0  # 2g 更慢，避免“飞太快看不清”
            vy_min, vy_max = 0.0, 1.6

        # 同步训练版的起始高度范围（像素）
        y0_px_min = 100
        y0_px_max = 450

        # 目标反弹分布（保持原有功能与结构）
        target_bounce_distribution = {
            0: int(n_trials * 0.35),
            1: int(n_trials * 0.35),
            2: int(n_trials * 0.30),
        }
        total_target = sum(target_bounce_distribution.values())
        if total_target < n_trials:
            target_bounce_distribution[0] += n_trials - total_target

        bounce_counts = {0: 0, 1: 0, 2: 0}
        attempts = 0
        max_attempts = n_trials * 500

        while len(conditions) < n_trials:
            attempts += 1

            if attempts > max_attempts:
                print(f"Warning: Only generated {len(conditions)}/{n_trials} conditions.")
                print(f"Distribution: 0 bounce: {bounce_counts[0]}, 1 bounce: {bounce_counts[1]}, 2 bounce: {bounce_counts[2]}")
                # 接受任何有效轨迹填充剩余
                while len(conditions) < n_trials:
                    x0 = random.uniform(
                        self.config.launch_x_ratio[0] * self.world_width_m,
                        self.config.launch_x_ratio[1] * self.world_width_m,
                    )
                    y0_px = random.uniform(y0_px_min, y0_px_max)
                    y0_px = max(80, min(y0_px, self.height - 50))
                    y0 = y0_px / self.ppm
                    vx = random.uniform(vx_min, vx_max)
                    vy = random.uniform(vy_min, vy_max)  # 向上

                    sim = self._simulate_condition(x0, y0, vx, vy, gravity_multiplier)
                    if sim is not None:
                        path, duration, final_y, bounce_count = sim
                        if bounce_count <= 2:
                            conditions.append(
                                TrialCondition(
                                    x0_m=x0, y0_m=y0, vx_mps=vx, vy_mps=vy,
                                    path=path, duration=duration, final_y_m=final_y, bounce_count=bounce_count,
                                )
                            )
                            if len(conditions) >= n_trials:
                                break
                break

            # 选择目标反弹次数
            target_bounce = None
            for bounce, count in bounce_counts.items():
                if count < target_bounce_distribution[bounce]:
                    target_bounce = bounce
                    break
            if target_bounce is None:
                target_bounce = random.choices([0, 1, 2], weights=[35, 35, 30])[0]

            x0 = random.uniform(
                self.config.launch_x_ratio[0] * self.world_width_m,
                self.config.launch_x_ratio[1] * self.world_width_m,
            )

            # 根据目标反弹调整参数（保留原有逻辑，但速度/高度范围已与训练同步）
            if target_bounce == 0:
                vx = random.uniform(vx_min, min(vx_max, vx_min + (vx_max - vx_min) * 0.7))
                vx_ratio = (vx - vx_min) / (vx_max - vx_min) if vx_max > vx_min else 0.5
                if vx_ratio < 0.3:
                    y0_px = random.uniform(100, 300)
                elif vx_ratio < 0.6:
                    y0_px = random.uniform(120, 350)
                else:
                    y0_px = random.uniform(150, 400)
                y0_px = max(y0_px_min, min(y0_px, y0_px_max))
                vy_range = (0.0, min(vy_max, 0.8))
            elif target_bounce == 1:
                vx = random.uniform(vx_min, vx_max)
                vx_ratio = (vx - vx_min) / (vx_max - vx_min) if vx_max > vx_min else 0.5
                if vx_ratio < 0.3:
                    y0_px = random.uniform(100, 350)
                elif vx_ratio < 0.6:
                    y0_px = random.uniform(120, 400)
                else:
                    y0_px = random.uniform(150, 450)
                y0_px = max(80, min(y0_px, self.height - 50))
                vy_range = (0.0, min(vy_max, 1.0))
            else:
                vx = random.uniform(vx_min, vx_max)
                vx_ratio = (vx - vx_min) / (vx_max - vx_min) if vx_max > vx_min else 0.5
                if vx_ratio < 0.3:
                    y0_px = random.uniform(100, 450)
                else:
                    y0_px = random.uniform(80, min(500, self.height - 30))
                y0_px = max(60, min(y0_px, self.height - 30))
                vy_range = (0.0, vy_max)

            y0 = (max(y0_px_min, min(y0_px, y0_px_max))) / self.ppm
            vy = random.uniform(vy_range[0], vy_range[1])

            sim = self._simulate_condition(x0, y0, vx, vy, gravity_multiplier)
            if sim is None:
                continue

            path, duration, final_y, bounce_count = sim

            if bounce_count == target_bounce:
                if bounce_counts[bounce_count] < target_bounce_distribution[bounce_count]:
                    conditions.append(
                        TrialCondition(
                            x0_m=x0, y0_m=y0, vx_mps=vx, vy_mps=vy,
                            path=path, duration=duration, final_y_m=final_y, bounce_count=bounce_count,
                        )
                    )
                    bounce_counts[bounce_count] += 1
            elif attempts > max_attempts * 0.3:
                if bounce_counts[bounce_count] < target_bounce_distribution[bounce_count] * 1.5:
                    conditions.append(
                        TrialCondition(
                            x0_m=x0, y0_m=y0, vx_mps=vx, vy_mps=vy,
                            path=path, duration=duration, final_y_m=final_y, bounce_count=bounce_count,
                        )
                    )
                    bounce_counts[bounce_count] += 1

        print(f"Generated {len(conditions)} conditions for g={gravity_multiplier:.1f}.")
        print(f"Distribution: 0 bounce: {bounce_counts[0]}, 1 bounce: {bounce_counts[1]}, 2 bounce: {bounce_counts[2]}")
        return conditions

    # ------------------------------------------------------------------#
    # Break handling                                                    #
    # ------------------------------------------------------------------#

    def _show_break_screen(self, completed_trials: int, next_gravity: float) -> bool:
        self._draw_break_screen(completed_trials, next_gravity)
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

    def run_trial(self, trial_index: int, condition: TrialCondition, gravity_multiplier: float,
                  occlusion: bool) -> bool:
        path = condition.path
        duration = condition.duration
        final_y_m = condition.final_y_m

        start_px = (int(path[0][1] * self.ppm), int(path[0][2] * self.ppm))

        # Fixation before every trial - 遮挡一直存在
        self._show_fixation(self.fixation_duration, gravity_multiplier, path if occlusion else None)

        if self.first_trial_requires_space:
            stage = "ready"
            self.first_trial_requires_space = False
        else:
            stage = "auto_delay"
            auto_timer = self.auto_launch_delay

        elapsed = 0.0
        motion_start_time = 0.0
        prediction_y_px: Optional[float] = None
        prediction_x_px: Optional[float] = None
        response_time: Optional[float] = None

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
                        motion_start_time = pygame.time.get_ticks() / 1000.0
                if (
                        event.type == pygame.MOUSEBUTTONDOWN
                        and event.button == 1
                        and stage not in {"ready", "auto_delay"}
                        and prediction_y_px is None
                ):
                    click_time = pygame.time.get_ticks() / 1000.0
                    prediction_x_px = float(event.pos[0])
                    prediction_y_px = float(event.pos[1])
                    prediction_y_px = max(self.ball_radius_px, min(self.height - self.ball_radius_px, prediction_y_px))
                    # Accurate response time: from motion start to click
                    if stage == "motion":
                        response_time = click_time - motion_start_time
                    else:
                        response_time = duration
                    # Save result
                    actual_x_px = self.target_x_px
                    actual_y_px = final_y_m * self.ppm
                    actual_time = duration

                    self.results.append(
                        TrialResult(
                            trial_index=trial_index + 1,
                            gravity_multiplier=gravity_multiplier,
                            gravity_mps2=gravity_mps2,
                            occlusion=occlusion,
                            x0_m=condition.x0_m,
                            y0_m=condition.y0_m,
                            vx_mps=condition.vx_mps,
                            vy_mps=condition.vy_mps,
                            speed_mps=math.hypot(condition.vx_mps, condition.vy_mps),
                            actual_y_m=final_y_m,
                            actual_y_px=actual_y_px,
                            predicted_y_px=prediction_y_px,
                            predicted_x_px=prediction_x_px,
                            actual_time=actual_time,
                            predicted_time=response_time,
                        )
                    )
                    # Always show click position (both occlusion and non-occlusion)
                    stage = "show_click"
                    break

            if stage == "ready":
                self._draw_ready_screen(trial_index, start_px, gravity_multiplier, path if occlusion else None)
                continue

            if stage == "auto_delay":
                auto_timer -= dt
                self._draw_auto_ready_screen(trial_index, start_px, auto_timer, gravity_multiplier,
                                             path if occlusion else None)
                if auto_timer <= 0.0:
                    stage = "motion"
                    elapsed = 0.0
                    motion_start_time = pygame.time.get_ticks() / 1000.0
                continue

            if stage == "motion":
                elapsed = min(elapsed + dt, duration)
                idx = min(int(elapsed / self.config.physics_step), len(path) - 1)
                _, x_m, y_m = path[idx]
                ball_pos_px = (int(x_m * self.ppm), int(y_m * self.ppm))
                self._draw_motion_frame(trial_index, ball_pos_px, waiting_for_click=True,
                                        gravity_multiplier=gravity_multiplier, path=path, elapsed=elapsed,
                                        occlusion=occlusion)
                if elapsed >= duration - 1e-6 and prediction_y_px is None:
                    stage = "await_click"
                continue

            if stage == "await_click":
                final_px = (int(path[-1][1] * self.ppm), int(path[-1][2] * self.ppm))
                self._draw_motion_frame(trial_index, final_px, waiting_for_click=True,
                                        gravity_multiplier=gravity_multiplier, path=path, elapsed=duration,
                                        occlusion=occlusion)
                continue

            if stage == "show_click" and prediction_x_px is not None and prediction_y_px is not None:
                # Show click position briefly (0.5 seconds)
                click_elapsed = 0.0
                click_duration = 0.5
                while click_elapsed < click_duration:
                    click_dt = self.clock.tick(self.config.frame_rate) / 1000.0
                    click_elapsed += click_dt
                    self._draw_click_marker(prediction_x_px, prediction_y_px, gravity_multiplier, trial_index,
                                            path if occlusion else None)
                stage = "post_click"
                continue

            if stage == "post_click":
                # Show fixation before next trial (use training's feedback duration for timing consistency)
                self._show_fixation(self.config.feedback_duration, gravity_multiplier, path if occlusion else None)
                return True  # Go to next trial

        return False

    # ------------------------------------------------------------------#
    # Main loop & persistence                                           #
    # ------------------------------------------------------------------#

    def run(self) -> None:
        self.participant_info = self.collect_participant_info()
        self._init_pygame()

        # Generate trial conditions for each gravity condition
        gravity_conditions = list(self.config.gravity_conditions)
        random.shuffle(gravity_conditions)  # Randomize order

        print("M-Pong test experiment started.")
        print(f"Gravity conditions order: {[f'{g:.1f}g' for g in gravity_conditions]}")
        print(f"Occlusion: {'Enabled' if self.participant_info.use_occlusion else 'Disabled'}")

        # Generate all conditions
        all_trials: List[Tuple[float, TrialCondition]] = []
        for gravity in gravity_conditions:
            conditions = self._generate_conditions(gravity, self.config.trials_per_condition)
            random.shuffle(conditions)
            for cond in conditions:
                all_trials.append((gravity, cond))

        print(f"Generated {len(all_trials)} total trial conditions.")

        trial_count = 0
        for i, (gravity, condition) in enumerate(all_trials):
            trial_count += 1

            # Break between gravity blocks (after each 100 trials)
            if i > 0 and i % self.config.trials_per_condition == 0:
                next_gravity_idx = (i // self.config.trials_per_condition)
                if next_gravity_idx < len(gravity_conditions):
                    next_gravity = gravity_conditions[next_gravity_idx]
                else:
                    next_gravity = None

                if next_gravity is not None:
                    if not self._show_break_screen(i, next_gravity):
                        print("Experiment terminated during break.")
                        break

            keep_running = self.run_trial(trial_count - 1, condition, gravity, self.participant_info.use_occlusion)
            if not keep_running:
                print("Experiment terminated by user.")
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
                    "gender": self.participant_info.gender,
                    "age": self.participant_info.age,
                    "experience": self.participant_info.experience,
                    "trial_index": r.trial_index,
                    "gravity_multiplier": r.gravity_multiplier,
                    "gravity_mps2": r.gravity_mps2,
                    "occlusion": r.occlusion,
                    "actual_x": self.target_x_px,
                    "actual_y": r.actual_y_px,
                    "predicted_x": r.predicted_x_px,
                    "predicted_y": r.predicted_y_px,
                    "actual_time": r.actual_time,
                    "predicted_time": r.predicted_time,
                }
            )

        df = pd.DataFrame(rows)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{self.config.subject_id}_{timestamp}_test.csv"
        filepath = os.path.join(self.data_path, filename)
        df.to_csv(filepath, index=False, encoding="utf-8-sig")
        print(f"Results saved to {filepath}")


# -----------------------------------------------------------------------------
# Entry point
# -----------------------------------------------------------------------------

def main() -> None:
    init_console_encoding()
    config = ExperimentConfig()
    experiment = MPongTestExperiment(config)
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
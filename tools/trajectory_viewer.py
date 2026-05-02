"""
3D Trajectory Viewer with MuJoCo
Visualize cricket ball trajectories in 3D with the MuJoCo scene.

Features:
- 2D trajectory visualization from virtual camera
- 3D MuJoCo animation
- Bounce point marking
- Wide lines and pitch boundaries
- Replay capability without closing window
"""

import csv
import argparse
import sys
from pathlib import Path
import threading
import time
import queue

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import mujoco
import mujoco.viewer as mujoco_viewer

from sim.camera_geometry import default_umpire_calibration, project_world_to_image


PITCH_LENGTH = 20.12
STUMP_HALF_WIDTH = 0.1143
STUMP_HEIGHT = 0.711


def backend_to_viewer_point(x, y, z, has_kind):
    if has_kind:
        return [x, y, z]
    return [x, PITCH_LENGTH - z, y]


class MuJoCoTrajectoryViewer:
    """MuJoCo viewer for cricket ball trajectory animation."""
    
    def __init__(self, scene_path):
        self.scene_path = scene_path
        self.sim = None
        self.data = None
        self.ball_id = None
        self._running = False
        self._stop_requested = False
        self.trajectory_3d = None
        self.viewer = None
        
    def load_trajectory(self, csv_path):
        """Load 3D trajectory from CSV file."""
        observed = []
        target = []
        
        with open(csv_path, "r") as f:
            reader = csv.DictReader(f)
            for row in reader:
                kind = row.get("kind", "")
                has_kind = "kind" in row and kind in ("observed", "target")
                try:
                    x = float(row.get("x", row.get("x_pred")))
                    y = float(row.get("y", row.get("y_pred")))
                    z = float(row.get("z", row.get("z_pred")))
                    point = backend_to_viewer_point(x, y, z, has_kind)

                    if kind == "observed":
                        observed.append(point)
                    elif kind == "target":
                        target.append(point)
                    elif kind == "":
                        observed.append(point)
                except (ValueError, KeyError):
                    continue
        
        self.observed_3d = np.array(observed) if observed else np.empty((0, 3))
        self.target_3d = np.array(target) if target else np.empty((0, 3))
        
        return self.observed_3d, self.target_3d
    
    def detect_bounce(self, trajectory_3d):
        """Detect bounce point in trajectory."""
        if len(trajectory_3d) < 3:
            return None
        
        z = trajectory_3d[:, 2]  # Height
        min_z_idx = np.argmin(z)
        
        if min_z_idx > 0 and min_z_idx < len(z) - 1 and z[min_z_idx] < 0.15:
            return trajectory_3d[min_z_idx]
        return None
    
    def launch_viewer(self, trajectory_3d=None):
        """Launch MuJoCo viewer with trajectory animation."""
        if trajectory_3d is not None:
            self.trajectory_3d = trajectory_3d
        
        if self.trajectory_3d is None or len(self.trajectory_3d) == 0:
            return None
        
        # Initialize MuJoCo
        self.sim = mujoco.MjModel.from_xml_path(self.scene_path)
        self.data = mujoco.MjData(self.sim)
        
        # Get ball geometry ID
        try:
            self.ball_id = self.sim.geom("ball_geom").id
        except:
            self.ball_id = 0
        
        self._running = True
        self._stop_requested = False
        
        def animate():
            try:
                with mujoco_viewer.launch_passive(self.sim, self.data) as viewer:
                    self.viewer = viewer
                    
                    # Set camera view (from umpire position)
                    viewer.cam.distance = 15
                    viewer.cam.azimuth = 180
                    viewer.cam.elevation = -15
                    viewer.cam.lookat[:] = np.array([0, 8, 0.8])
                    
                    step = 0
                    while viewer.is_running() and not self._stop_requested:
                        if step < len(self.trajectory_3d):
                            # Update ball position
                            pos = self.trajectory_3d[step]
                            if self.ball_id > 0 and self.ball_id < len(self.data.geom_xpos):
                                self.data.geom_xpos[self.ball_id] = pos
                            
                            viewer.sync()
                            time.sleep(0.02)
                            step += 1
                        else:
                            # Loop animation
                            step = 0
                            time.sleep(0.1)
                    
                    self._running = False
            except Exception as e:
                print(f"Viewer error: {e}")
                self._running = False
        
        thread = threading.Thread(target=animate, daemon=True)
        thread.start()
        return thread
    
    def stop(self):
        """Stop the viewer."""
        self._stop_requested = True
        self._running = False


class TrajectoryViewerApp:
    """Main application for trajectory visualization."""
    
    def __init__(self, root, scene_path=None):
        self.root = root
        self.root.title("Cricket Ball Trajectory Viewer")
        self.root.geometry("1400x800")

        self.scene_path = scene_path or "scenes/testing_scene.xml"
        self.csv_file = None
        self.mujoco_viewer = None
        self.viewer_thread = None
        
        # Data storage
        self.observed_data = []
        self.target_data = []
        self.observed_3d = None
        self.target_3d = None
        self.image_width = 1280
        self.image_height = 720
        self.canvas_width = 640
        self.canvas_height = 360
        self.auto_zoom_2d = tk.BooleanVar(value=True)
        self.show_apparent_size = tk.BooleanVar(value=False)
        self.calibration = default_umpire_calibration()

        self._create_ui()

    def _create_ui(self):
        # Control panel at top
        control_frame = ttk.Frame(self.root, padding=10)
        control_frame.pack(fill=tk.X)

        ttk.Button(
            control_frame, text="Load Scene", command=self._select_scene, width=12
        ).pack(side=tk.LEFT, padx=5)
        self.scene_label = ttk.Label(control_frame, text=f"Scene: {Path(self.scene_path).name}")
        self.scene_label.pack(side=tk.LEFT, padx=5)

        ttk.Button(
            control_frame, text="Load CSV", command=self._select_csv, width=12
        ).pack(side=tk.LEFT, padx=5)
        self.csv_label = ttk.Label(control_frame, text="No CSV loaded")
        self.csv_label.pack(side=tk.LEFT, padx=5)

        ttk.Separator(control_frame, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=10)

        ttk.Button(
            control_frame, text="Play 3D", command=self._play_3d, width=10
        ).pack(side=tk.LEFT, padx=5)
        
        ttk.Button(
            control_frame, text="Stop", command=self._stop_viewer, width=10
        ).pack(side=tk.LEFT, padx=5)
        
        ttk.Button(
            control_frame, text="Replay", command=self._replay, width=10
        ).pack(side=tk.LEFT, padx=5)

        # Main content area
        content = ttk.Frame(self.root)
        content.pack(fill=tk.BOTH, expand=True)

        # Left panel - 2D visualization
        left_frame = ttk.LabelFrame(content, text="Synthetic Umpire Camera Image Plane", padding=5)
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, padx=5, pady=5)

        self.canvas_2d = tk.Canvas(
            left_frame, width=self.canvas_width, height=self.canvas_height, bg="#1a1a2e"
        )
        self.canvas_2d.pack()
        ttk.Checkbutton(
            left_frame,
            text="Auto-zoom 2D track",
            variable=self.auto_zoom_2d,
            command=lambda: self._draw_2d_view(int(self.slider.get()) if hasattr(self, "slider") else 0),
        ).pack(anchor=tk.W, pady=(4, 0))
        ttk.Checkbutton(
            left_frame,
            text="Show apparent ball size",
            variable=self.show_apparent_size,
            command=lambda: self._draw_2d_view(int(self.slider.get()) if hasattr(self, "slider") else 0),
        ).pack(anchor=tk.W)

        # Right panel - Info and controls
        right_frame = ttk.Frame(content)
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, padx=5, pady=5)

        # Info panel
        info_frame = ttk.LabelFrame(right_frame, text="Trajectory Info", padding=10)
        info_frame.pack(fill=tk.BOTH, expand=True, pady=5)

        self.info_text = tk.Text(info_frame, height=15, width=45)
        self.info_text.pack(fill=tk.BOTH, expand=True)

        # Legend panel
        legend_frame = ttk.LabelFrame(right_frame, text="Legend", padding=10)
        legend_frame.pack(fill=tk.X, pady=5)

        ttk.Label(legend_frame, text="Cyan: observed ball centre track", foreground="cyan").pack(anchor=tk.W)
        ttk.Label(legend_frame, text="Red: target/no-pad ball centre", foreground="red").pack(anchor=tk.W)
        ttk.Label(legend_frame, text="Yellow: current frame", foreground="yellow").pack(anchor=tk.W)
        ttk.Label(legend_frame, text="Green: bounce point", foreground="green").pack(anchor=tk.W)
        ttk.Label(legend_frame, text="Orange: calibrated stumps", foreground="#c28a46").pack(anchor=tk.W)

        # Playback controls
        playback_frame = ttk.LabelFrame(right_frame, text="2D Playback", padding=10)
        playback_frame.pack(fill=tk.X, pady=5)

        self.slider = ttk.Scale(
            playback_frame, from_=0, to=100, orient=tk.HORIZONTAL,
            command=self._on_slider_change
        )
        self.slider.pack(fill=tk.X)
        
        btn_frame = ttk.Frame(playback_frame)
        btn_frame.pack(fill=tk.X, pady=5)
        
        ttk.Button(btn_frame, text="▶ Play", command=self._play_2d, width=8).pack(side=tk.LEFT, padx=2)
        ttk.Button(btn_frame, text="⏸ Pause", command=self._pause_2d, width=8).pack(side=tk.LEFT, padx=2)
        ttk.Button(btn_frame, text="⏹ Reset", command=self._reset_2d, width=8).pack(side=tk.LEFT, padx=2)

        self.frame_label = ttk.Label(playback_frame, text="Frame: 0 / 0")
        self.frame_label.pack()

    def _select_scene(self):
        filename = filedialog.askopenfilename(
            title="Select MuJoCo Scene XML",
            initialdir="scenes",
            filetypes=[("XML files", "*.xml"), ("All files", "*.*")]
        )
        if filename:
            self.scene_path = filename
            self.scene_label.config(text=f"Scene: {Path(filename).name}")

    def _select_csv(self):
        filename = filedialog.askopenfilename(
            title="Select CSV Trajectory File",
            initialdir="outputs/datasets",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
        )
        if filename:
            self._load_csv(filename)

    def _load_csv(self, filepath):
        try:
            observed = []
            target = []

            with open(filepath, "r") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    kind = row.get("kind", "")
                    has_kind = "kind" in row and kind in ("observed", "target")
                    try:
                        u = float(row["u"])
                        v = float(row["v"])
                        x = float(row.get("x", row.get("x_pred")))
                        y = float(row.get("y", row.get("y_pred")))
                        z = float(row.get("z", row.get("z_pred")))
                        vx, vy, vz = backend_to_viewer_point(x, y, z, has_kind)
                        r_px = float(row.get("r_px", 3.0))
                        point = {"u": u, "v": v, "x": vx, "y": vy, "z": vz, "r_px": r_px}

                        if kind == "observed":
                            observed.append(point)
                        elif kind == "target":
                            target.append(point)
                        elif kind == "":
                            # New ray-plane CSVs have no observed/target split;
                            # each file is one complete synthetic trajectory.
                            observed.append(point)
                    except (ValueError, KeyError):
                        continue

            self.csv_file = filepath
            self.observed_data = observed
            self.target_data = target
            
            # Convert to 3D arrays
            self.observed_3d = np.array([[d["x"], d["y"], d["z"]] for d in observed]) if observed else np.empty((0, 3))
            self.target_3d = np.array([[d["x"], d["y"], d["z"]] for d in target]) if target else np.empty((0, 3))

            # Update UI
            self.csv_label.config(text=Path(filepath).name)
            total_frames = len(observed) + len(target)
            self.slider.config(to=max(1, total_frames - 1))
            self.slider.set(0)
            
            # Update info
            self._update_info()
            self._draw_2d_view(0)

        except Exception as e:
            messagebox.showerror("Error", f"Failed to load CSV: {e}")

    def _update_info(self):
        self.info_text.delete(1.0, tk.END)
        self.info_text.insert(tk.END, f"File: {Path(self.csv_file).name}\n\n")
        self.info_text.insert(tk.END, f"Observed frames: {len(self.observed_data)}\n")
        self.info_text.insert(tk.END, f"Target frames: {len(self.target_data)}\n")
        self.info_text.insert(tk.END, f"Total frames: {len(self.observed_data) + len(self.target_data)}\n\n")
        pos = self.calibration.position
        self.info_text.insert(tk.END, "Synthetic camera:\n")
        self.info_text.insert(tk.END, f"  Position: x={pos[0]:.2f}m, height={pos[1]:.2f}m, z={pos[2]:.2f}m\n")
        self.info_text.insert(tk.END, f"  Focal length: {self.calibration.focal_length:.0f}px\n")
        self.info_text.insert(tk.END, f"  Image: {self.image_width}x{self.image_height}\n\n")
        
        # Detect and show bounce
        if len(self.observed_3d) > 0:
            min_z_idx = np.argmin(self.observed_3d[:, 2])
            if self.observed_3d[min_z_idx, 2] < 0.15:
                bounce = self.observed_3d[min_z_idx]
                self.info_text.insert(tk.END, f"Bounce detected at:\n")
                self.info_text.insert(tk.END, f"  Y: {bounce[1]:.2f}m, Z: {bounce[2]:.3f}m\n\n")
        
        if self.observed_data:
            obs = self.observed_data
            u_vals = [d["u"] for d in obs]
            v_vals = [d["v"] for d in obs]
            visible_count = sum(
                0 <= d["u"] <= self.image_width and 0 <= d["v"] <= self.image_height
                for d in obs
            )
            self.info_text.insert(tk.END, f"Observed 2D range:\n")
            self.info_text.insert(tk.END, f"  U: {min(u_vals):.1f} - {max(u_vals):.1f}\n")
            self.info_text.insert(tk.END, f"  V: {min(v_vals):.1f} - {max(v_vals):.1f}\n")
            self.info_text.insert(tk.END, f"  Visible in image: {visible_count}/{len(obs)}\n")
            r_vals = [d.get("r_px", 0.0) for d in obs]
            if any(r_vals):
                self.info_text.insert(tk.END, f"  Apparent radius: {min(r_vals):.2f} - {max(r_vals):.2f}px\n")
        
        if self.target_data:
            tgt = self.target_data
            u_vals = [d["u"] for d in tgt]
            v_vals = [d["v"] for d in tgt]
            visible_count = sum(
                0 <= d["u"] <= self.image_width and 0 <= d["v"] <= self.image_height
                for d in tgt
            )
            self.info_text.insert(tk.END, f"\nTarget 2D range:\n")
            self.info_text.insert(tk.END, f"  U: {min(u_vals):.1f} - {max(u_vals):.1f}\n")
            self.info_text.insert(tk.END, f"  V: {min(v_vals):.1f} - {max(v_vals):.1f}\n")
            self.info_text.insert(tk.END, f"  Visible in image: {visible_count}/{len(tgt)}\n")

    def _draw_2d_view(self, frame_idx):
        """Draw 2D image-plane ball-centre coordinates and apparent ball size."""
        self.canvas_2d.delete("all")

        # Calibrated wicket reference projected with the same camera as the data.
        stump_points = np.array(
            [
                [-STUMP_HALF_WIDTH, 0.0, PITCH_LENGTH],
                [-STUMP_HALF_WIDTH, STUMP_HEIGHT, PITCH_LENGTH],
                [0.0, 0.0, PITCH_LENGTH],
                [0.0, STUMP_HEIGHT, PITCH_LENGTH],
                [STUMP_HALF_WIDTH, 0.0, PITCH_LENGTH],
                [STUMP_HALF_WIDTH, STUMP_HEIGHT, PITCH_LENGTH],
            ],
            dtype=np.float32,
        )
        stump_uv = project_world_to_image(stump_points, self.calibration)

        all_points = []
        for d in self.observed_data + self.target_data:
            if 0 <= d["u"] <= self.image_width and 0 <= d["v"] <= self.image_height:
                all_points.append([d["u"], d["v"]])
        for u, v in stump_uv:
            if 0 <= u <= self.image_width and 0 <= v <= self.image_height:
                all_points.append([float(u), float(v)])

        if self.auto_zoom_2d.get() and all_points:
            pts = np.asarray(all_points)
            pad_u = max(40.0, 0.25 * (pts[:, 0].max() - pts[:, 0].min() + 1.0))
            pad_v = max(40.0, 0.25 * (pts[:, 1].max() - pts[:, 1].min() + 1.0))
            view_u_min = max(0.0, pts[:, 0].min() - pad_u)
            view_u_max = min(float(self.image_width), pts[:, 0].max() + pad_u)
            view_v_min = max(0.0, pts[:, 1].min() - pad_v)
            view_v_max = min(float(self.image_height), pts[:, 1].max() + pad_v)
        else:
            view_u_min = 0.0
            view_u_max = float(self.image_width)
            view_v_min = 0.0
            view_v_max = float(self.image_height)

        sx = self.canvas_width / max(view_u_max - view_u_min, 1.0)
        sy = self.canvas_height / max(view_v_max - view_v_min, 1.0)

        def to_canvas(u, v):
            return (u - view_u_min) * sx, (v - view_v_min) * sy

        def visible(u, v):
            return 0 <= u <= self.image_width and 0 <= v <= self.image_height

        def segment_in_view(a, b):
            u1, v1 = float(a[0]), float(a[1])
            u2, v2 = float(b[0]), float(b[1])
            return not (
                max(u1, u2) < view_u_min
                or min(u1, u2) > view_u_max
                or max(v1, v2) < view_v_min
                or min(v1, v2) > view_v_max
            )

        full_image_scale = min(
            self.canvas_width / float(self.image_width),
            self.canvas_height / float(self.image_height),
        )

        def marker_radius(d, base=2.0, cap=8.0):
            if not self.show_apparent_size.get():
                return base
            # Keep apparent radius readable without letting auto-zoom turn it
            # into huge blobs. The value still reflects the original image scale.
            return max(base, min(cap, d.get("r_px", 3.0) * full_image_scale * 2.5))

        # This is the ML image coordinate plane, not a rendered video frame.
        self.canvas_2d.create_rectangle(
            0, 0, self.canvas_width, self.canvas_height,
            fill="#1a1a2e", outline="white"
        )
        self.canvas_2d.create_text(
            10, 10,
            text=(
                f"Umpire camera centre track, view u={view_u_min:.0f}-{view_u_max:.0f}, "
                f"v={view_v_min:.0f}-{view_v_max:.0f}"
            ),
            anchor=tk.NW,
            fill="#cccccc",
            font=("Arial", 9),
        )

        # Draw calibrated stumps and bails. These are not guessed from the CSV;
        # they are projected from the known synthetic pitch/stump geometry.
        stump_labels = ["x=-0.084", "x=0", "x=+0.084"]
        for stump_idx, i in enumerate(range(0, len(stump_uv), 2)):
            u1, v1 = stump_uv[i]
            u2, v2 = stump_uv[i + 1]
            if segment_in_view(stump_uv[i], stump_uv[i + 1]):
                x1, y1 = to_canvas(u1, v1)
                x2, y2 = to_canvas(u2, v2)
                self.canvas_2d.create_line(x1, y1, x2, y2, fill="#ffb347", width=3)
                self.canvas_2d.create_text(
                    x2,
                    y2 - 12,
                    text=stump_labels[stump_idx],
                    fill="#ffdf80",
                    font=("Arial", 7),
                )
        if segment_in_view(stump_uv[0], stump_uv[4]):
            base_left = to_canvas(stump_uv[0, 0], stump_uv[0, 1])
            base_right = to_canvas(stump_uv[4, 0], stump_uv[4, 1])
            self.canvas_2d.create_line(*base_left, *base_right, fill="#ffb347", width=2)
        if segment_in_view(stump_uv[1], stump_uv[5]):
            top_left = to_canvas(stump_uv[1, 0], stump_uv[1, 1])
            top_right = to_canvas(stump_uv[5, 0], stump_uv[5, 1])
            self.canvas_2d.create_line(*top_left, *top_right, fill="#ffdf80", width=3)
            label_x = (top_left[0] + top_right[0]) * 0.5
            label_y = min(top_left[1], top_right[1]) - 10
            self.canvas_2d.create_text(
                label_x,
                label_y,
                text="STUMPS / X LATERAL",
                fill="#ffdf80",
                font=("Arial", 8, "bold"),
            )
        
        # Draw observed trajectory (cyan)
        if self.observed_data:
            obs_arr = np.array([[d["u"], d["v"]] for d in self.observed_data])
            for i in range(len(obs_arr) - 1):
                if not (visible(obs_arr[i, 0], obs_arr[i, 1]) and visible(obs_arr[i + 1, 0], obs_arr[i + 1, 1])):
                    continue
                x1, y1 = to_canvas(obs_arr[i, 0], obs_arr[i, 1])
                x2, y2 = to_canvas(obs_arr[i + 1, 0], obs_arr[i + 1, 1])
                self.canvas_2d.create_line(
                    x1, y1, x2, y2,
                    fill="cyan", width=2
                )
            # Draw points
            for i, d in enumerate(self.observed_data):
                if not visible(d["u"], d["v"]):
                    continue
                x, y = to_canvas(d["u"], d["v"])
                color = "#00ffff" if i < len(self.observed_data) - 1 else "white"
                radius = marker_radius(d)
                self.canvas_2d.create_oval(
                    x - radius, y - radius,
                    x + radius, y + radius,
                    fill=color, outline=color
                )
        
        # Draw target trajectory (red)
        if self.target_data:
            for d in self.target_data:
                if not visible(d["u"], d["v"]):
                    continue
                x, y = to_canvas(d["u"], d["v"])
                radius = marker_radius(d, cap=7.0)
                self.canvas_2d.create_oval(
                    x - radius, y - radius,
                    x + radius, y + radius,
                    fill="#ff4444", outline="#ff4444"
                )
        
        # Draw bounce point (green)
        if len(self.observed_3d) > 0:
            min_z_idx = np.argmin(self.observed_3d[:, 2])
            if self.observed_3d[min_z_idx, 2] < 0.15:
                # Find corresponding 2D position
                if min_z_idx < len(self.observed_data):
                    bounce_2d = self.observed_data[min_z_idx]
                    if not visible(bounce_2d["u"], bounce_2d["v"]):
                        return
                    x, y = to_canvas(bounce_2d["u"], bounce_2d["v"])
                    self.canvas_2d.create_oval(
                        x - 8, y - 8,
                        x + 8, y + 8,
                        outline="lime", width=3
                    )
                    self.canvas_2d.create_text(
                        x, y - 15,
                        text="BOUNCE", fill="lime", font=("Arial", 8)
                    )
        
        # Draw current position marker
        if frame_idx < len(self.observed_data):
            pos = self.observed_data[frame_idx]
            if visible(pos["u"], pos["v"]):
                x, y = to_canvas(pos["u"], pos["v"])
                self.canvas_2d.create_oval(
                    x - 8, y - 8,
                    x + 8, y + 8,
                    outline="yellow", width=3
                )
        elif self.target_data:
            target_frame = frame_idx - len(self.observed_data)
            if 0 <= target_frame < len(self.target_data):
                pos = self.target_data[target_frame]
                if visible(pos["u"], pos["v"]):
                    x, y = to_canvas(pos["u"], pos["v"])
                    self.canvas_2d.create_oval(
                        x - 8, y - 8,
                        x + 8, y + 8,
                        outline="yellow", width=3
                    )
        
        # Update frame label
        total = len(self.observed_data) + len(self.target_data)
        self.frame_label.config(text=f"Frame: {frame_idx} / {total}")

    def _on_slider_change(self, value):
        frame_idx = int(float(value))
        self._draw_2d_view(frame_idx)

    def _play_2d(self):
        self.is_playing_2d = True
        self._animate_2d()

    def _pause_2d(self):
        self.is_playing_2d = False

    def _reset_2d(self):
        self.is_playing_2d = False
        self.slider.set(0)
        self._draw_2d_view(0)

    def _animate_2d(self):
        if not getattr(self, 'is_playing_2d', False):
            return

        current = int(self.slider.get())
        total = len(self.observed_data) + len(self.target_data)
        
        if current < total - 1:
            self.slider.set(current + 1)
            self._draw_2d_view(current + 1)
            self.root.after(33, self._animate_2d)  # ~30 fps
        else:
            self.is_playing_2d = False

    def _play_3d(self):
        if not self.csv_file:
            messagebox.showwarning("Warning", "Please load a CSV file first.")
            return

        if not Path(self.scene_path).exists():
            messagebox.showerror("Error", f"Scene not found: {self.scene_path}")
            return

        # Combine observed and target for full trajectory
        if len(self.observed_3d) > 0 and len(self.target_3d) > 0:
            full_trajectory = np.vstack([self.observed_3d, self.target_3d])
        elif len(self.observed_3d) > 0:
            full_trajectory = self.observed_3d
        else:
            return

        # Stop existing viewer
        if self.mujoco_viewer:
            self.mujoco_viewer.stop()
        
        # Create and launch new viewer
        self.mujoco_viewer = MuJoCoTrajectoryViewer(self.scene_path)
        self.mujoco_viewer.trajectory_3d = full_trajectory
        self.viewer_thread = self.mujoco_viewer.launch_viewer()
        
        self.info_text.insert(tk.END, "\n\nPlaying 3D trajectory...")

    def _stop_viewer(self):
        if self.mujoco_viewer:
            self.mujoco_viewer.stop()
            self.info_text.insert(tk.END, "\nViewer stopped.")

    def _replay(self):
        """Replay the 3D animation."""
        self._stop_viewer()
        self.root.after(500, self._play_3d)


def main():
    import sys
    
    scene_path = None
    csv_path = None
    
    if len(sys.argv) > 1:
        csv_path = sys.argv[1]
    if len(sys.argv) > 2:
        scene_path = sys.argv[2]
    
    root = tk.Tk()
    app = TrajectoryViewerApp(root, scene_path)
    
    if csv_path and Path(csv_path).exists():
        app._load_csv(csv_path)
    
    root.mainloop()


if __name__ == "__main__":
    main()

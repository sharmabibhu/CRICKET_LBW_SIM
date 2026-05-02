"""
CSV Trajectory Viewer
Visualize cricket ball trajectories from the virtual camera's monocular view.
"""

import csv
import argparse
from pathlib import Path

import numpy as np
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import mujoco
import mujoco.viewer as mujoco_viewer


class TrajectoryViewerApp:
    def __init__(self, root):
        self.root = root
        self.root.title("CSV Trajectory Viewer")
        self.root.geometry("1000x700")

        self.csv_file = None
        self.trajectory_data = None
        self.frame_index = 0
        self.is_playing = False

        self._create_ui()

    def _create_ui(self):
        # Control frame
        control_frame = ttk.Frame(self.root, padding=10)
        control_frame.pack(fill=tk.X)

        ttk.Button(
            control_frame, text="Open CSV File", command=self._open_csv
        ).pack(side=tk.LEFT, padx=5)

        self.file_label = ttk.Label(control_frame, text="No file loaded")
        self.file_label.pack(side=tk.LEFT, padx=10)

        ttk.Button(
            control_frame, text="Play", command=self._play, width=8
        ).pack(side=tk.LEFT, padx=5)

        ttk.Button(
            control_frame, text="Pause", command=self._pause, width=8
        ).pack(side=tk.LEFT, padx=5)

        ttk.Button(
            control_frame, text="Reset", command=self._reset, width=8
        ).pack(side=tk.LEFT, padx=5)

        # Slider
        self.slider = ttk.Scale(
            control_frame, from_=0, to=100, orient=tk.HORIZONTAL,
            command=self._on_slider_change
        )
        self.slider.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=10)

        self.frame_label = ttk.Label(control_frame, text="Frame: 0")
        self.frame_label.pack(side=tk.LEFT, padx=10)

        # Info frame
        info_frame = ttk.LabelFrame(self.root, text="Trajectory Info", padding=10)
        info_frame.pack(side=tk.LEFT, fill=tk.BOTH, padx=10, pady=10)

        self.info_text = tk.Text(info_frame, height=25, width=35)
        self.info_text.pack(fill=tk.BOTH, expand=True)

        # Canvas frame for visualization
        self.canvas_frame = ttk.Frame(self.root)
        self.canvas_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, pady=10)

        self.canvas = tk.Canvas(
            self.canvas_frame, width=640, height=720,
            bg="black"
        )
        self.canvas.pack()

    def _open_csv(self):
        filename = filedialog.askopenfilename(
            title="Select CSV file",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
        )

        if filename:
            self._load_csv(filename)

    def _load_csv(self, filepath):
        try:
            observed_data = []
            target_data = []

            with open(filepath, "r") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    kind = row.get("kind", "")
                    try:
                        u = float(row["u"])
                        v = float(row["v"])
                        if kind == "observed":
                            observed_data.append((u, v))
                        elif kind == "target":
                            target_data.append((u, v))
                    except (ValueError, KeyError):
                        continue

            self.trajectory_data = {
                "observed": observed_data,
                "target": target_data,
            }
            self.csv_file = filepath
            self.frame_index = 0

            # Update UI
            self.file_label.config(text=Path(filepath).name)
            total_frames = len(observed_data) + len(target_data)
            self.slider.config(to=max(1, total_frames - 1))

            # Update info
            self._update_info(filepath, observed_data, target_data)

            # Draw first frame
            self._draw_frame(0)

        except Exception as e:
            messagebox.showerror("Error", f"Failed to load CSV: {e}")

    def _update_info(self, filepath, observed, target):
        self.info_text.delete(1.0, tk.END)
        self.info_text.insert(tk.END, f"File: {Path(filepath).name}\n\n")
        self.info_text.insert(tk.END, f"Observed frames: {len(observed)}\n")
        self.info_text.insert(tk.END, f"Target frames: {len(target)}\n")
        self.info_text.insert(tk.END, f"Total frames: {len(observed) + len(target)}\n\n")

        if observed:
            self.info_text.insert(tk.END, "Observed trajectory range:\n")
            obs_arr = np.array(observed)
            self.info_text.insert(tk.END, f"  U: {obs_arr[:,0].min():.1f} - {obs_arr[:,0].max():.1f}\n")
            self.info_text.insert(tk.END, f"  V: {obs_arr[:,1].min():.1f} - {obs_arr[:,1].max():.1f}\n\n")

        if target:
            self.info_text.insert(tk.END, "Target trajectory range:\n")
            tgt_arr = np.array(target)
            self.info_text.insert(tk.END, f"  U: {tgt_arr[:,0].min():.1f} - {tgt_arr[:,0].max():.1f}\n")
            self.info_text.insert(tk.END, f"  V: {tgt_arr[:,1].min():.1f} - {tgt_arr[:,1].max():.1f}\n")

    def _draw_frame(self, frame_idx):
        self.canvas.delete("all")

        if self.trajectory_data is None:
            return

        observed = self.trajectory_data["observed"]
        target = self.trajectory_data["target"]

        # Draw observed trajectory (blue)
        if observed:
            obs_arr = np.array(observed)
            for i in range(len(obs_arr) - 1):
                self.canvas.create_line(
                    obs_arr[i, 0], obs_arr[i, 1],
                    obs_arr[i+1, 0], obs_arr[i+1, 1],
                    fill="blue", width=2
                )
            # Draw points up to current frame
            obs_to_draw = min(frame_idx + 1, len(observed))
            for i in range(obs_to_draw):
                color = "cyan" if i < obs_to_draw - 1 else "white"
                self.canvas.create_oval(
                    observed[i][0] - 3, observed[i][1] - 3,
                    observed[i][0] + 3, observed[i][1] + 3,
                    fill=color, outline=color
                )

        # Draw target trajectory (red) - only up to current frame in target region
        if target and frame_idx >= len(observed):
            target_frame = frame_idx - len(observed)
            tgt_arr = np.array(target)
            for i in range(min(target_frame + 1, len(target))):
                self.canvas.create_oval(
                    target[i][0] - 3, target[i][1] - 3,
                    target[i][0] + 3, target[i][1] + 3,
                    fill="red", outline="red"
                )

        # Draw current position marker
        if frame_idx < len(observed):
            pos = observed[frame_idx]
            self.canvas.create_oval(
                pos[0] - 8, pos[1] - 8,
                pos[0] + 8, pos[1] + 8,
                outline="yellow", width=3
            )
        elif target:
            target_frame = frame_idx - len(observed)
            if 0 <= target_frame < len(target):
                pos = target[target_frame]
                self.canvas.create_oval(
                    pos[0] - 8, pos[1] - 8,
                    pos[0] + 8, pos[1] + 8,
                    outline="yellow", width=3
                )

        self.frame_label.config(text=f"Frame: {frame_idx}")

    def _on_slider_change(self, value):
        if self.trajectory_data:
            self.frame_index = int(float(value))
            self._draw_frame(self.frame_index)

    def _play(self):
        if self.trajectory_data is None:
            return

        self.is_playing = True
        self._animate()

    def _pause(self):
        self.is_playing = False

    def _reset(self):
        self.is_playing = False
        self.frame_index = 0
        self.slider.set(0)
        self._draw_frame(0)

    def _animate(self):
        if not self.is_playing:
            return

        total_frames = len(self.trajectory_data["observed"]) + len(self.trajectory_data["target"])

        if self.frame_index < total_frames - 1:
            self.frame_index += 1
            self.slider.set(self.frame_index)
            self._draw_frame(self.frame_index)
            self.root.after(33, self._animate)  # ~30 fps
        else:
            self.is_playing = False


def main():
    root = tk.Tk()
    app = TrajectoryViewerApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
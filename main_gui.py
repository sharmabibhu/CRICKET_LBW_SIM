"""
Main GUI for Cricket LBW Simulation and ML Project.
Supports:
1. Training/data generation
2. Testing in MuJoCo with pad
3. Visualizing ML-predicted trajectory in a new MuJoCo no-pad scene
"""

import tkinter as tk
import os
import numpy as np
from datetime import datetime
from tkinter import ttk, messagebox, scrolledtext
import threading
import time
from pathlib import Path
import numpy as np
import mujoco
import matplotlib.pyplot as plt

try:
    import mujoco.viewer as mujoco_viewer
except Exception:
    mujoco_viewer = None

from sim.dataset_generator import UmpireViewDatasetGenerator
from sim.delivery_model import DeliveryModel
from sim.mujoco_simulator import CricketSimulator
from learning.predict import TrajectoryPredictor_Inference
from learning.online_correction import train_online_trajectory_corrector
from train_direct_transformer import train_direct_transformer
from sim.camera_geometry import apparent_ball_radius_px, default_umpire_calibration, project_world_to_image


class CricketLBWApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Cricket LBW Simulation & ML System")
        self.root.geometry("520x800")
        self.root.minsize(460, 620)
        self.prediction_sim = None
        self.prediction_viewer_thread = None
        self.prediction_viewer_ready = threading.Event()
        self.prediction_viewer_stop = threading.Event()
        self.prediction_lock = threading.Lock()
        self.project_root = Path(__file__).parent
        self.scenes_dir = self.project_root / "scenes"
        self.output_dir = self.project_root / "outputs"
        self.models_dir = self.output_dir / "models"
        self.datasets_dir = self.output_dir / "datasets"
        self.checkpoints_dir = self.project_root / "checkpoints"
        self.camera_calibration = default_umpire_calibration()

        self.mode = tk.StringVar(value="training")
        self.predictor = None

        self.viewer_lock = threading.Lock()
        self.simulator = None
        self.viewer_thread = None
        self.viewer_stop_event = threading.Event()

        self.last_delivery = None
        self.last_observed_3d = None
        self.last_observed_2d = None
        self.last_predicted_2d = None
        self.last_pad_hit_detected = False

        self._create_ui()

    def _append_status(self, text):
        def update():
            if hasattr(self, "test_result_text") and self.test_result_text.winfo_exists():
                self.test_result_text.insert(tk.END, text)
                self.test_result_text.see(tk.END)

        self.root.after(0, update)

    def _show_error(self, title, message):
        self.root.after(0, lambda: messagebox.showerror(title, message))

    def _create_ui(self):
        mode_frame = ttk.LabelFrame(self.root, text="Mode Selection", padding=10)
        mode_frame.pack(fill=tk.X, padx=10, pady=5)

        ttk.Radiobutton(
            mode_frame,
            text="Training Mode (Data Generation)",
            variable=self.mode,
            value="training",
            command=self._switch_mode,
        ).pack(anchor=tk.W)

        ttk.Radiobutton(
            mode_frame,
            text="Testing Mode (Inference)",
            variable=self.mode,
            value="testing",
            command=self._switch_mode,
        ).pack(anchor=tk.W)

        self.content_frame = ttk.Frame(self.root)
        self.content_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        self._switch_mode()

    def _switch_mode(self):
        for widget in self.content_frame.winfo_children():
            widget.destroy()

        if self.mode.get() == "training":
            self._create_training_ui()
        else:
            self._create_testing_ui()

    # ==========================================================
    # TRAINING UI
    # ==========================================================

    def _create_training_ui(self):
        left_panel = ttk.Frame(self.content_frame)
        left_panel.pack(side=tk.LEFT, fill=tk.BOTH, padx=(0, 5))

        params_frame = ttk.LabelFrame(
            left_panel,
            text="Dataset Generation Parameters",
            padding=10,
        )
        params_frame.pack(fill=tk.X, pady=5)

        ttk.Label(params_frame, text="Number of samples:").grid(row=0, column=0, sticky=tk.W)
        self.train_num_samples = tk.IntVar(value=500)
        ttk.Entry(params_frame, textvariable=self.train_num_samples, width=10).grid(row=0, column=1)

        ttk.Label(params_frame, text="Output format:").grid(row=1, column=0, sticky=tk.W, pady=5)
        self.train_output_format = tk.StringVar(value="csv")
        ttk.Combobox(
            params_frame,
            textvariable=self.train_output_format,
            values=["csv"],
            state="readonly",
            width=8,
        ).grid(row=1, column=1)

        ttk.Label(params_frame, text="Scene:").grid(row=2, column=0, sticky=tk.W, pady=5)
        self.train_scene = tk.StringVar(value="testing")
        ttk.Combobox(
            params_frame,
            textvariable=self.train_scene,
            values=["testing"],
            state="readonly",
            width=8,
        ).grid(row=2, column=1)

        self.train_generate_btn = ttk.Button(
            params_frame,
            text="Generate Reconstruction Dataset",
            command=self._generate_dataset,
        )
        self.train_generate_btn.grid(row=3, column=0, columnspan=2, sticky=tk.EW, pady=10)

        self.train_model_btn = ttk.Button(
            params_frame,
            text="Train Direct Transformer Model",
            command=self._train_direct_transformer_model,
        )
        self.train_model_btn.grid(row=4, column=0, columnspan=2, sticky=tk.EW, pady=5)

        self.train_progress = tk.DoubleVar(value=0)
        ttk.Progressbar(
            params_frame,
            length=250,
            variable=self.train_progress,
            maximum=100,
        ).grid(row=5, column=0, columnspan=2, sticky=tk.EW)

        self.train_status_label = ttk.Label(params_frame, text="Ready")
        self.train_status_label.grid(row=6, column=0, columnspan=2, sticky=tk.W, pady=5)

        recent_frame = ttk.LabelFrame(left_panel, text="Recent Datasets", padding=10)
        recent_frame.pack(fill=tk.BOTH, expand=True, pady=5)

        self.train_recent_listbox = tk.Listbox(recent_frame, height=15)
        self.train_recent_listbox.pack(fill=tk.BOTH, expand=True)

        self._refresh_dataset_list()

    def _generate_dataset(self):
        print("GENERATE BUTTON CLICKED", flush=True)

        try:
            scene_path = self.scenes_dir / "testing_scene.xml"
            print("Scene path:", scene_path, flush=True)

            if not scene_path.exists():
                messagebox.showerror("Error", f"Scene not found: {scene_path}")
                return

            generator = UmpireViewDatasetGenerator(
                scene_path=str(scene_path),
                output_dir=str(self.datasets_dir),
                no_pad_scene_path=str(self.scenes_dir / "testing_no_pad_scene.xml"),
            )

            generator.generate_dataset(
                num_samples=self.train_num_samples.get()
            )

            messagebox.showinfo("Success", "Dataset generated successfully.")
            self._refresh_dataset_list()

        except Exception as e:
            print("ERROR:", repr(e), flush=True)
            messagebox.showerror("Error", str(e))

    def _train_direct_transformer_model(self):
        self.train_model_btn.config(state=tk.DISABLED)
        self.train_status_label.config(text="Training direct Transformer model...")

        def worker():
            try:
                checkpoint = train_direct_transformer(
                    dataset_dir=str(self.datasets_dir),
                    checkpoint_path=str(self.checkpoints_dir / "direct_transformer.pt"),
                    epochs=20,
                    batch_size=32,
                )
                self.root.after(0, lambda: self.train_status_label.config(text=f"Training complete: {checkpoint}"))
                self.root.after(0, lambda: messagebox.showinfo("Training", f"Saved checkpoint:\n{checkpoint}"))
            except Exception as e:
                error_message = str(e)
                self.root.after(0, lambda: self.train_status_label.config(text=f"Training error: {error_message}"))
                self.root.after(0, lambda: messagebox.showerror("Training Error", error_message))
            finally:
                self.root.after(0, lambda: self.train_model_btn.config(state=tk.NORMAL))

        threading.Thread(target=worker, daemon=True).start()
    def _refresh_dataset_list(self):
        if not hasattr(self, "train_recent_listbox"):
            return

        self.train_recent_listbox.delete(0, tk.END)

        if self.datasets_dir.exists():
            for dataset_dir in sorted(
                self.datasets_dir.iterdir(),
                reverse=True,
                key=lambda x: x.stat().st_mtime,
            )[:10]:
                if dataset_dir.is_dir():
                    csv_count = len(list(dataset_dir.rglob("*.csv")))
                    self.train_recent_listbox.insert(
                        tk.END,
                        f"{dataset_dir.name} ({csv_count} files)",
                    )

    # ==========================================================
    # TESTING UI
    # ==========================================================

    def _create_testing_ui(self):
        left_panel = ttk.Frame(self.content_frame)
        left_panel.pack(side=tk.LEFT, fill=tk.BOTH, padx=(0, 5))

        model_frame = ttk.LabelFrame(left_panel, text="Model Selection", padding=10)
        model_frame.pack(fill=tk.X, pady=5)

        self.test_model_path = tk.StringVar()
        model_listbox = tk.Listbox(model_frame, height=6)
        model_listbox.grid(row=0, column=0, columnspan=2, sticky=tk.EW, pady=5)

        self.model_files = sorted(self.models_dir.glob("*.pt"))
        self.model_files += sorted(self.checkpoints_dir.glob("*.pt"))
        for model_file in self.model_files:
            model_listbox.insert(tk.END, model_file.name)

        def on_model_select(evt):
            selection = model_listbox.curselection()
            if selection:
                model_file = self.model_files[selection[0]]
                self.test_model_path.set(str(model_file))
                self._load_model(str(model_file))

        model_listbox.bind("<<ListboxSelect>>", on_model_select)

        self.test_model_info = ttk.Label(model_frame, text="No model loaded", foreground="red")
        self.test_model_info.grid(row=1, column=0, columnspan=2, sticky=tk.W, pady=5)

        delivery_frame = ttk.LabelFrame(left_panel, text="Delivery Parameters", padding=10)
        delivery_frame.pack(fill=tk.X, pady=5)

        ttk.Label(delivery_frame, text="Height (m):").grid(row=0, column=0, sticky=tk.W)
        self.test_height = tk.DoubleVar(value=2.0)
        ttk.Entry(delivery_frame, textvariable=self.test_height, width=10).grid(row=0, column=1)

        ttk.Label(delivery_frame, text="Speed (m/s):").grid(row=1, column=0, sticky=tk.W, pady=5)
        self.test_speed = tk.DoubleVar(value=30.0)
        ttk.Entry(delivery_frame, textvariable=self.test_speed, width=10).grid(row=1, column=1)

        ttk.Label(delivery_frame, text="Line (m):").grid(row=2, column=0, sticky=tk.W, pady=5)
        self.test_line = tk.DoubleVar(value=0.0)
        ttk.Entry(delivery_frame, textvariable=self.test_line, width=10).grid(row=2, column=1)

        ttk.Label(delivery_frame, text="Ball Type:").grid(row=3, column=0, sticky=tk.W, pady=5)
        self.test_ball_type = tk.StringVar(value="Fast")
        ttk.Combobox(
            delivery_frame,
            textvariable=self.test_ball_type,
            values=["Fast", "Spin"],
            state="readonly",
            width=8,
        ).grid(row=3, column=1)

        self.open_viewer_btn = ttk.Button(
            delivery_frame,
            text="Open 3D Viewer",
            command=self._open_3d_viewer,
        )
        self.open_viewer_btn.grid(row=4, column=0, columnspan=2, sticky=tk.EW, pady=5)

        self.deliver_3d_btn = ttk.Button(
            delivery_frame,
            text="Deliver in 3D Viewer",
            command=self._deliver_in_3d_viewer,
            state=tk.DISABLED,
        )
        self.deliver_3d_btn.grid(row=5, column=0, columnspan=2, sticky=tk.EW, pady=5)

        self.predict_trajectory_btn = ttk.Button(
            delivery_frame,
            text="Visualize Predicted Trajectory",
            command=self._visualize_predicted_trajectory,
            state=tk.DISABLED,
        )
        self.predict_trajectory_btn.grid(row=6, column=0, columnspan=2, sticky=tk.EW, pady=10)

        result_frame = ttk.LabelFrame(left_panel, text="Status", padding=10)
        result_frame.pack(fill=tk.BOTH, expand=True, pady=5)

        self.test_result_text = scrolledtext.ScrolledText(result_frame, height=18, width=45)
        self.test_result_text.pack(fill=tk.BOTH, expand=True)

    def _load_model(self, model_path):
        try:
            self.predictor = TrajectoryPredictor_Inference(model_path, model_type="tcn")
            self.test_model_info.config(text=f"✓ Loaded: {Path(model_path).name}", foreground="green")
            self._append_status(f"Loaded model: {Path(model_path).name}\n")
        except Exception as e:
            self.predictor = None
            self.test_model_info.config(text=f"Error: {str(e)}", foreground="red")
            messagebox.showerror("Model Error", str(e))

    # ==========================================================
    # MUJOCO VIEWER
    # ==========================================================

    def _open_3d_viewer(self):
        if self.viewer_thread is not None and self.viewer_thread.is_alive():
            messagebox.showinfo("3D Viewer", "3D viewer is already open.")
            return

        scene_path = self.scenes_dir / "testing_scene.xml"

        if not scene_path.exists():
            messagebox.showerror("Error", f"Scene not found: {scene_path}")
            return

        try:
            with self.viewer_lock:
                self.simulator = CricketSimulator(str(scene_path))

            self.viewer_stop_event.clear()
            self.viewer_thread = threading.Thread(target=self._launch_3d_viewer, daemon=True)
            self.viewer_thread.start()

            self._append_status("Opening 3D viewer with pad...\n")

            time.sleep(0.5)

            self.deliver_3d_btn.config(state=tk.NORMAL)
            self._append_status("3D viewer ready.\n")

        except Exception as e:
            messagebox.showerror("Error", f"Unable to launch 3D viewer: {e}")

    def _launch_3d_viewer(self):
        try:
            viewer_module = mujoco_viewer
            if viewer_module is None:
                import mujoco.viewer as viewer_module

            with viewer_module.launch_passive(self.simulator.model, self.simulator.data) as viewer:
                viewer.cam.distance = 20
                viewer.cam.azimuth = 180
                viewer.cam.elevation = -20
                viewer.cam.lookat[:] = np.array([0, 8, 0.8])

                while viewer.is_running() and not self.viewer_stop_event.is_set():
                    with self.viewer_lock:
                        viewer.sync()
                    time.sleep(0.01)

        except Exception as e:
            self._append_status(f"3D viewer error: {e}\n")

        finally:
            self.viewer_stop_event.set()

    # ==========================================================
    # SIMULATION AND PREDICTION
    # ==========================================================

    def _make_delivery_dict(self):
        return {
            "release_height": self.test_height.get(),
            "speed_ms": self.test_speed.get(),
            "speed_kmh": self.test_speed.get() * 3.6,
            "release_line": self.test_line.get(),
            "bounce_y": 7.0,
            "arm": "right",
            "wicket_type": "over",
            "spin_type": "none" if self.test_ball_type.get() == "Fast" else "leg_spin",
            "swing_type": "none",
            "spin_intensity": 0.0 if self.test_ball_type.get() == "Fast" else 0.5,
            "swing_intensity": 0.0,
        }

    def detect_pad_contact(self, simulator):
        pad_geom_names = {
            "batsman_pad_lower_geom",
            "batsman_pad_upper_geom",
            "leg_guard_geom",
        }

        ball_geom_id = simulator.model.geom("ball_geom").id
        pad_geom_ids = {simulator.model.geom(name).id for name in pad_geom_names}

        for i in range(simulator.data.ncon):
            contact = simulator.data.contact[i]
            g1 = contact.geom1
            g2 = contact.geom2

            if (g1 == ball_geom_id and g2 in pad_geom_ids) or (
                g2 == ball_geom_id and g1 in pad_geom_ids
            ):
                return True

        return False

    def project_3d_to_front_view(self, traj_3d):
        if traj_3d is None or len(traj_3d) == 0:
            return np.array([])

        traj_3d = np.asarray(traj_3d)
        # MuJoCo convention here: [x lateral, y distance-to-stumps, z height].
        # New backend convention: [x lateral, y height, z length bowler->batter].
        backend_points = np.column_stack(
            [
                traj_3d[:, 0],
                traj_3d[:, 2],
                self.camera_calibration.stump_z - traj_3d[:, 1] * (self.camera_calibration.stump_z / 18.0),
            ]
        )
        uv = project_world_to_image(backend_points, self.camera_calibration)
        r_px = apparent_ball_radius_px(backend_points, self.camera_calibration)
        timestep = getattr(self.simulator, "timestep", 1.0 / 120.0) if self.simulator is not None else 1.0 / 120.0
        t = np.arange(len(uv), dtype=np.float32) * float(timestep)
        return np.column_stack([uv, r_px, t])

    def _deliver_in_3d_viewer(self):
        if self.simulator is None:
            messagebox.showwarning("3D Viewer", "Please open the 3D viewer first.")
            return

        if self.predictor is None:
            messagebox.showwarning("Model", "Please load a trained model first.")
            return

        self.deliver_3d_btn.config(state=tk.DISABLED)
        self.predict_trajectory_btn.config(state=tk.DISABLED)

        delivery = self._make_delivery_dict()
        self.last_delivery = delivery

        def deliver():
            try:
                self._append_status("Delivering ball until threshold/pad...\n")

                delivery_model = DeliveryModel()
                release_pos, release_quat, lin_vel, ang_vel = delivery_model.delivery_to_state(delivery)

                with self.viewer_lock:
                    self.simulator.set_ball_state(release_pos, release_quat, lin_vel, ang_vel)

                observed_3d = []
                pad_hit = False
                threshold_y = 1.2

                display_step = 1.0 / 60.0
                step_count = max(1, int(display_step / self.simulator.timestep))
                max_steps = 3000

                for _ in range(max_steps):
                    with self.viewer_lock:
                        for _ in range(step_count):
                            self.simulator.step()
                            pos, _, _, _ = self.simulator.get_ball_state()

                            observed_3d.append(pos.copy())

                            if self.detect_pad_contact(self.simulator):
                                pad_hit = True
                                break

                            if pos[1] <= threshold_y:
                                break

                            if pos[2] < -1.0 or pos[1] < -2.0:
                                break

                    if pad_hit or pos[1] <= threshold_y or pos[2] < -1.0 or pos[1] < -2.0:
                        break

                    time.sleep(display_step)

                observed_3d = np.asarray(observed_3d)

                if len(observed_3d) < 5:
                    raise RuntimeError("Not enough observed frames before threshold/pad.")

                observed_2d = self.project_3d_to_front_view(observed_3d)

                prediction_output = self.predictor.predict(observed_2d)

                if isinstance(prediction_output, tuple):
                    predicted_trajectory = np.asarray(prediction_output[0])
                    outcome = prediction_output[1] if len(prediction_output) > 1 else "unknown"
                else:
                    predicted_trajectory = np.asarray(prediction_output)
                    outcome = "unknown"

                correction_metrics = {"trained": False, "reason": "prediction is not 3D"}
                if predicted_trajectory.ndim == 2 and predicted_trajectory.shape[1] >= 3:
                    self._append_status("Training inference-time correction network on observed 2D track...\n")
                    predicted_trajectory, correction_metrics = train_online_trajectory_corrector(
                        predicted_3d=predicted_trajectory[:, :3],
                        observed_2d=observed_2d,
                        observed_3d=observed_3d,
                        calibration=self.camera_calibration,
                    )
                    stump_idx = int(np.argmin(np.abs(predicted_trajectory[:, 1])))
                    at_stumps = predicted_trajectory[stump_idx]
                    hit_stumps = abs(at_stumps[0]) <= 0.1143 and 0.0 <= at_stumps[2] <= 0.711
                    outcome = "hitting" if hit_stumps else "missing"

                self.last_observed_3d = observed_3d
                self.last_observed_2d = observed_2d
                self.last_predicted_2d = predicted_trajectory
                self.last_pad_hit_detected = pad_hit

                self._append_status(
                    f"Delivery complete.\n"
                    f"Observed frames: {len(observed_3d)}\n"
                    f"Pad hit detected: {pad_hit}\n"
                    f"Prediction produced: {predicted_trajectory.shape}\n"
                    f"Online correction: {correction_metrics}\n"
                    f"Geometric outcome from prediction: {outcome}\n"
                    f"Click 'Visualize Predicted Trajectory' to replay prediction in no-pad MuJoCo scene.\n\n",
                )

                self.root.after(0, lambda: self.predict_trajectory_btn.config(state=tk.NORMAL))

            except Exception as e:
                error_message = str(e)
                self._append_status(f"Delivery/prediction error: {error_message}\n")
                self._show_error("Error", error_message)

            finally:
                self.root.after(0, lambda: self.deliver_3d_btn.config(state=tk.NORMAL))

        threading.Thread(target=deliver, daemon=True).start()

    # ==========================================================
    # PREDICTED TRAJECTORY MUJOCO PLAYBACK
    # ==========================================================

    def _visualize_predicted_trajectory(self):
        if self.last_predicted_2d is None or self.last_observed_3d is None:
            messagebox.showerror("Error", "No predicted trajectory available. Deliver the ball first.")
            return

        no_pad_scene = self.scenes_dir / "testing_no_pad_scene.xml"
        if not no_pad_scene.exists():
            messagebox.showerror("Error", f"No-pad scene not found: {no_pad_scene}")
            return

        predicted_3d = self._build_predicted_trajectory(
            self.last_observed_3d,
            self.last_predicted_2d
        )

        if predicted_3d is None or len(predicted_3d) < 2:
            messagebox.showerror("Error", "Predicted trajectory is empty.")
            return

        # Start prediction viewer once, then keep it alive
        if self.prediction_viewer_thread is None or not self.prediction_viewer_thread.is_alive():
            self.prediction_sim = CricketSimulator(str(no_pad_scene))
            self.prediction_viewer_stop.clear()
            self.prediction_viewer_ready.clear()

            self.prediction_viewer_thread = threading.Thread(
                target=self._launch_prediction_viewer,
                daemon=True
            )
            self.prediction_viewer_thread.start()

            self.prediction_viewer_ready.wait(timeout=3.0)

        def replay():
            try:
                self._append_status("Replaying actual observed segment, then predicted full trajectory...\n")

                quat = np.array([1.0, 0.0, 0.0, 0.0])
                zero_vel = np.zeros(3)

                for pos in self.last_observed_3d:
                    if self.prediction_viewer_stop.is_set():
                        break

                    with self.prediction_lock:
                        self.prediction_sim.set_ball_state(
                            np.asarray(pos, dtype=float),
                            quat,
                            zero_vel,
                            zero_vel
                        )

                    time.sleep(0.015)

                time.sleep(0.35)

                for pos in predicted_3d:
                    if self.prediction_viewer_stop.is_set():
                        break

                    with self.prediction_lock:
                        self.prediction_sim.set_ball_state(
                            np.asarray(pos, dtype=float),
                            quat,
                            zero_vel,
                            zero_vel
                        )

                    time.sleep(0.015)

                self._append_status("Replay complete. Showing actual observed + predicted full 3D path plot...\n")

                self.root.after(
                    0,
                    lambda: self._plot_actual_and_predicted_3d_path(
                        actual_observed_3d=self.last_observed_3d,
                        predicted_3d=predicted_3d,
                    )
                )

            except Exception as e:
                error_message = str(e)
                self._append_status(f"Replay error: {error_message}\n")
                self._show_error("Replay Error", error_message)

        threading.Thread(target=replay, daemon=True).start()

    def _launch_prediction_viewer(self):
        try:
            viewer_module = mujoco_viewer
            if viewer_module is None:
                import mujoco.viewer as viewer_module

            with viewer_module.launch_passive(
                self.prediction_sim.model,
                self.prediction_sim.data
            ) as viewer:

                viewer.cam.distance = 20
                viewer.cam.azimuth = 180
                viewer.cam.elevation = -20
                viewer.cam.lookat[:] = np.array([0, 0, 0.8])

                self.prediction_viewer_ready.set()

                while viewer.is_running() and not self.prediction_viewer_stop.is_set():
                    with self.prediction_lock:
                        viewer.sync()
                    time.sleep(0.01)

        except Exception as e:
            self._append_status(f"Prediction viewer error: {e}\n")


    def _build_predicted_trajectory(self, observed_3d, predicted_2d):
        observed_3d = np.asarray(observed_3d)
        predicted_2d = np.asarray(predicted_2d)

        if observed_3d.ndim != 2 or observed_3d.shape[1] != 3:
            return None

        if predicted_2d.ndim != 2 or predicted_2d.shape[1] < 2:
            return None

        if predicted_2d.shape[1] >= 3:
            return predicted_2d[:, :3].astype(float)

        # Convert predicted 2D front-view pixels back to approximate 3D
        last_y = observed_3d[-1, 1]
        x_pred = (predicted_2d[:, 0] - 640.0) / 650.0
        z_pred = (720.0 - predicted_2d[:, 1]) / 520.0
        y_pred = np.linspace(last_y, -1.0, len(predicted_2d))

        return np.column_stack([x_pred, y_pred, z_pred])


    def _plot_actual_and_predicted_3d_path(self, actual_observed_3d, predicted_3d):
        actual_observed_3d = np.asarray(actual_observed_3d)
        predicted_3d = np.asarray(predicted_3d)

        if actual_observed_3d.ndim != 2 or actual_observed_3d.shape[1] != 3:
            actual_observed_3d = np.empty((0, 3))

        if predicted_3d.ndim != 2 or predicted_3d.shape[1] != 3:
            messagebox.showerror("Plot Error", "Predicted trajectory must have shape (N, 3).")
            return

        all_plot_points = predicted_3d
        if len(actual_observed_3d) > 0:
            all_plot_points = np.vstack([actual_observed_3d, predicted_3d])

        y_min_data = float(np.nanmin(all_plot_points[:, 1]))
        y_max_data = float(np.nanmax(all_plot_points[:, 1]))
        x_abs = max(0.75, float(np.nanmax(np.abs(all_plot_points[:, 0]))) + 0.15)
        z_max_data = max(1.0, float(np.nanmax(all_plot_points[:, 2])) + 0.35)

        plot_y_min = min(-0.5, y_min_data - 0.5)
        plot_y_max = max(20.5, y_max_data + 0.5)
        x_min = -min(1.2, x_abs)
        x_max = min(1.2, x_abs)
        z_min = 0.0
        z_max = min(3.2, z_max_data)

        fig = plt.figure(figsize=(14, 8), constrained_layout=True)
        grid = fig.add_gridspec(2, 3, width_ratios=[2.4, 1.0, 1.0], height_ratios=[1.0, 1.0])
        ax = fig.add_subplot(grid[:, 0], projection="3d")
        ax_top = fig.add_subplot(grid[0, 1:])
        ax_side = fig.add_subplot(grid[1, 1:])

        # Pitch surface
        pitch_x = np.array([[x_min, x_max], [x_min, x_max]])
        pitch_y = np.array([[plot_y_min, plot_y_min], [plot_y_max, plot_y_max]])
        pitch_z = np.zeros_like(pitch_x)
        ax.plot_surface(pitch_x, pitch_y, pitch_z, alpha=0.12, color="#b8894a", linewidth=0)

        # Wide-line references
        for wide_x in (-0.45, 0.45):
            ax.plot([wide_x, wide_x], [plot_y_min, plot_y_max], [0.01, 0.01], color="white", linestyle=":", linewidth=1)

        if len(actual_observed_3d) > 0:
            ax.plot(
                actual_observed_3d[:, 0],
                actual_observed_3d[:, 1],
                actual_observed_3d[:, 2],
                linewidth=3,
                color="#1f77b4",
                label="Actual available path"
            )
            ax.scatter(
                actual_observed_3d[0, 0],
                actual_observed_3d[0, 1],
                actual_observed_3d[0, 2],
                color="#1f77b4",
                s=45,
                marker="o",
                label="Actual start"
            )
            ax.scatter(
                actual_observed_3d[-1, 0],
                actual_observed_3d[-1, 1],
                actual_observed_3d[-1, 2],
                color="#1f77b4",
                s=55,
                marker="x",
                label="Actual last seen"
            )

        ax.plot(
            predicted_3d[:, 0],
            predicted_3d[:, 1],
            predicted_3d[:, 2],
            linestyle="--",
            linewidth=2.5,
            color="#ff7f0e",
            label="Predicted full path"
        )
        ax.scatter(predicted_3d[0, 0], predicted_3d[0, 1], predicted_3d[0, 2], color="#ff7f0e", s=45, marker="o", label="Predicted start")
        ax.scatter(predicted_3d[-1, 0], predicted_3d[-1, 1], predicted_3d[-1, 2], color="#ff7f0e", s=55, marker="s", label="Predicted end")

        bounce_idx = int(np.argmin(predicted_3d[:, 2]))
        bounce_point = predicted_3d[bounce_idx]
        ax.scatter(
            bounce_point[0],
            bounce_point[1],
            bounce_point[2],
            color="limegreen",
            s=70,
            marker="D",
            label="Predicted bounce/min height"
        )

        stump_cross_idx = int(np.argmin(np.abs(predicted_3d[:, 1])))
        stump_cross = predicted_3d[stump_cross_idx]
        ax.scatter(
            stump_cross[0],
            stump_cross[1],
            stump_cross[2],
            color="black",
            s=65,
            marker="^",
            label="Predicted stump plane"
        )

        # Draw stumps at y = 0
        stump_x = [-0.0843, 0.0, 0.0843]
        stump_height = 0.711

        for x in stump_x:
            ax.plot(
                [x, x],
                [0, 0],
                [0, stump_height],
                linewidth=4,
                color="#2ca02c",
                label="Stumps" if x == stump_x[0] else None
            )

        # Stump plane reference
        ax.plot([x_min, x_max], [0, 0], [0, 0], color="black", linewidth=1.5)
        ax.plot([x_min, x_max], [0, 0], [stump_height, stump_height], color="black", linestyle=":", linewidth=1)

        ax.set_xlabel("X line across stumps (m)")
        ax.set_ylabel("Y distance to stumps (m)")
        ax.set_zlabel("Z height (m)")
        ax.set_title("3D LBW Reconstruction: Actual Available + Predicted Full Trajectory")

        ax.legend()
        ax.grid(True)

        ax.set_xlim(x_min, x_max)
        ax.set_ylim(plot_y_min, plot_y_max)
        ax.set_zlim(z_min, z_max)
        ax.view_init(elev=18, azim=-68)

        try:
            ax.set_box_aspect((1.3, 5.0, 1.4))
        except Exception:
            pass

        # Top-down view: line and length
        if len(actual_observed_3d) > 0:
            ax_top.plot(actual_observed_3d[:, 1], actual_observed_3d[:, 0], color="#1f77b4", linewidth=2, label="Actual")
        ax_top.plot(predicted_3d[:, 1], predicted_3d[:, 0], color="#ff7f0e", linestyle="--", linewidth=2, label="Predicted")
        ax_top.scatter(predicted_3d[0, 1], predicted_3d[0, 0], color="#ff7f0e", s=30, marker="o")
        ax_top.scatter(predicted_3d[-1, 1], predicted_3d[-1, 0], color="#ff7f0e", s=35, marker="s")
        ax_top.scatter(bounce_point[1], bounce_point[0], color="limegreen", s=45)
        ax_top.axvline(0, color="black", linewidth=1)
        ax_top.axhline(-0.1143, color="#2ca02c", linestyle=":", linewidth=1)
        ax_top.axhline(0.1143, color="#2ca02c", linestyle=":", linewidth=1)
        ax_top.set_xlim(plot_y_max, plot_y_min)
        ax_top.set_ylim(x_min, x_max)
        ax_top.set_xlabel("Distance to stumps (m)")
        ax_top.set_ylabel("Line x (m)")
        ax_top.set_title("Top-down: line and length")
        ax_top.grid(True, alpha=0.35)
        ax_top.legend(loc="upper right")

        # Side view: bounce and height
        if len(actual_observed_3d) > 0:
            ax_side.plot(actual_observed_3d[:, 1], actual_observed_3d[:, 2], color="#1f77b4", linewidth=2, label="Actual")
        ax_side.plot(predicted_3d[:, 1], predicted_3d[:, 2], color="#ff7f0e", linestyle="--", linewidth=2, label="Predicted")
        ax_side.scatter(predicted_3d[0, 1], predicted_3d[0, 2], color="#ff7f0e", s=30, marker="o")
        ax_side.scatter(predicted_3d[-1, 1], predicted_3d[-1, 2], color="#ff7f0e", s=35, marker="s")
        ax_side.scatter(bounce_point[1], bounce_point[2], color="limegreen", s=45, label="Bounce/min height")
        ax_side.scatter(stump_cross[1], stump_cross[2], color="black", s=45, marker="^", label="Stump plane")
        ax_side.axvline(0, color="black", linewidth=1)
        ax_side.axhline(0.711, color="#2ca02c", linestyle=":", linewidth=1, label="Stump height")
        ax_side.set_xlim(plot_y_max, plot_y_min)
        ax_side.set_ylim(z_min, z_max)
        ax_side.set_xlabel("Distance to stumps (m)")
        ax_side.set_ylabel("Height (m)")
        ax_side.set_title("Side view: height and bounce")
        ax_side.grid(True, alpha=0.35)
        ax_side.legend(loc="upper right")

        self._plot_2d_projection_comparison(actual_observed_3d, predicted_3d)

        plt.show()

    def _plot_2d_projection_comparison(self, actual_observed_3d, predicted_3d):
        """Project actual/predicted 3D paths into the same 2D umpire camera."""
        predicted_uv = self.project_3d_to_front_view(predicted_3d)
        actual_uv = (
            self.project_3d_to_front_view(actual_observed_3d)
            if len(actual_observed_3d) > 0
            else np.empty((0, 3))
        )

        fig, ax = plt.subplots(figsize=(9, 5.5), constrained_layout=True)
        ax.set_title("2D Umpire-View Projection: Actual vs Predicted")
        ax.set_xlabel("u image coordinate (px)")
        ax.set_ylabel("v image coordinate (px)")
        ax.set_xlim(0, self.camera_calibration.image_width)
        ax.set_ylim(self.camera_calibration.image_height, 0)
        ax.grid(True, alpha=0.25)

        if len(actual_uv) > 0:
            ax.plot(actual_uv[:, 0], actual_uv[:, 1], color="#1f77b4", linewidth=2.5, label="Actual observed 2D")
            ax.scatter(actual_uv[0, 0], actual_uv[0, 1], color="#1f77b4", s=45, marker="o", label="Actual start")
            ax.scatter(actual_uv[-1, 0], actual_uv[-1, 1], color="#1f77b4", s=55, marker="x", label="Actual last seen")

        if len(actual_observed_3d) > 0:
            observed_y_min = float(np.min(actual_observed_3d[:, 1]))
            observed_y_max = float(np.max(actual_observed_3d[:, 1]))
            predicted_observed_mask = (
                (predicted_3d[:, 1] >= observed_y_min)
                & (predicted_3d[:, 1] <= observed_y_max)
            )
        else:
            predicted_observed_mask = np.zeros(len(predicted_3d), dtype=bool)

        if predicted_observed_mask.any():
            ax.plot(
                predicted_uv[predicted_observed_mask, 0],
                predicted_uv[predicted_observed_mask, 1],
                color="#ff7f0e",
                linewidth=2.4,
                label="Predicted over observed span",
            )
        ax.plot(predicted_uv[:, 0], predicted_uv[:, 1], color="#ff7f0e", linestyle="--", linewidth=1.8, alpha=0.7, label="Predicted full 2D")
        ax.scatter(predicted_uv[0, 0], predicted_uv[0, 1], color="#ff7f0e", s=45, marker="o", label="Predicted start")
        ax.scatter(predicted_uv[-1, 0], predicted_uv[-1, 1], color="#ff7f0e", s=55, marker="s", label="Predicted end")

        if len(actual_uv) > 1 and predicted_observed_mask.any():
            pred_span = predicted_uv[predicted_observed_mask, :2]
            t_pred = np.linspace(0.0, 1.0, len(pred_span))
            t_actual = np.linspace(0.0, 1.0, len(actual_uv))
            pred_on_actual = np.column_stack(
                [
                    np.interp(t_actual, t_pred, pred_span[:, 0]),
                    np.interp(t_actual, t_pred, pred_span[:, 1]),
                ]
            )
            rmse = float(np.sqrt(np.mean((pred_on_actual - actual_uv[:, :2]) ** 2)))
            ax.text(
                0.02,
                0.03,
                f"Observed-span reprojection RMSE: {rmse:.1f}px",
                transform=ax.transAxes,
                ha="left",
                va="bottom",
                bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "0.8"},
            )

        stump_points = np.array(
            [
                [-0.1143, 0.0, self.camera_calibration.stump_z],
                [-0.1143, 0.711, self.camera_calibration.stump_z],
                [0.0, 0.0, self.camera_calibration.stump_z],
                [0.0, 0.711, self.camera_calibration.stump_z],
                [0.1143, 0.0, self.camera_calibration.stump_z],
                [0.1143, 0.711, self.camera_calibration.stump_z],
            ],
            dtype=np.float32,
        )
        stump_uv = project_world_to_image(stump_points, self.camera_calibration)
        for i in range(0, len(stump_uv), 2):
            ax.plot(
                [stump_uv[i, 0], stump_uv[i + 1, 0]],
                [stump_uv[i, 1], stump_uv[i + 1, 1]],
                color="#2ca02c",
                linewidth=4,
                label="Stumps" if i == 0 else None,
            )
        ax.plot(stump_uv[[1, 5], 0], stump_uv[[1, 5], 1], color="#2ca02c", linewidth=2)

        ax.legend(loc="best")
if __name__ == "__main__":
    root = tk.Tk()
    app = CricketLBWApp(root)
    root.mainloop()

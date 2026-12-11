import os
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import pandas as pd
from PIL import Image, ImageTk

MAX_VIDEO_WIDTH = 720
MAX_VIDEO_HEIGHT = 480
NON_CAPTION_COLUMNS = {"video_name", "video_id", "video_source", "keyframe"}


class VideoCaptionViewer(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Video Caption Viewer")
        self.geometry("800x820")

        self.df = None
        self.video_folder = ""
        self.current_row = None
        self.cap = None
        self.playing = False
        self.frame_delay = 33
        self.current_photo = None
        self.updating_slider = False

        self._build_ui()

    def _build_ui(self):
        paths = ttk.Frame(self, padding=10)
        paths.pack(fill="x")

        ttk.Label(paths, text="Video folder:").grid(row=0, column=0, sticky="w")
        self.video_folder_var = tk.StringVar()
        ttk.Entry(paths, textvariable=self.video_folder_var, width=55).grid(row=0, column=1, padx=5)
        ttk.Button(paths, text="Browse", command=self.browse_video_folder).grid(row=0, column=2)

        ttk.Label(paths, text="Caption file (.jsonl):").grid(row=1, column=0, sticky="w", pady=(5, 0))
        self.caption_file_var = tk.StringVar()
        ttk.Entry(paths, textvariable=self.caption_file_var, width=55).grid(row=1, column=1, padx=5, pady=(5, 0))
        ttk.Button(paths, text="Browse", command=self.browse_caption_file).grid(row=1, column=2, pady=(5, 0))

        ttk.Button(paths, text="Load", command=self.load_data).grid(row=2, column=1, pady=8)

        select = ttk.Frame(self, padding=(10, 0))
        select.pack(fill="x")

        ttk.Label(select, text="Video:").grid(row=0, column=0, sticky="w")
        self.video_choice_var = tk.StringVar()
        self.video_combo = ttk.Combobox(select, textvariable=self.video_choice_var, width=45, state="readonly")
        self.video_combo.grid(row=0, column=1, padx=5)
        ttk.Button(select, text="Play Selected", command=self.play_selected).grid(row=0, column=2, padx=5)
        ttk.Button(select, text="Random", command=self.play_random).grid(row=0, column=3, padx=5)

        ttk.Label(select, text="Caption field:").grid(row=1, column=0, sticky="w", pady=(8, 0))
        self.caption_field_var = tk.StringVar()
        self.caption_field_combo = ttk.Combobox(select, textvariable=self.caption_field_var, width=30, state="readonly")
        self.caption_field_combo.grid(row=1, column=1, sticky="w", padx=5, pady=(8, 0))
        self.caption_field_combo.bind("<<ComboboxSelected>>", lambda e: self.update_caption_display())

        self.video_label = tk.Label(self, bg="black")
        self.video_label.pack(padx=10, pady=10)

        timeline = ttk.Frame(self, padding=(10, 0))
        timeline.pack(fill="x")
        self.timeline_var = tk.DoubleVar(value=0)
        self.timeline_scale = ttk.Scale(
            timeline, from_=0, to=1, orient="horizontal",
            variable=self.timeline_var, command=self.on_timeline_seek, state="disabled",
        )
        self.timeline_scale.pack(fill="x", padx=5)

        controls = ttk.Frame(self, padding=(10, 0))
        controls.pack(fill="x")
        self.play_pause_btn = ttk.Button(controls, text="Pause", command=self.toggle_play, state="disabled")
        self.play_pause_btn.pack(side="left", padx=5)
        self.reset_btn = ttk.Button(controls, text="Reset", command=self.reset_video, state="disabled")
        self.reset_btn.pack(side="left", padx=5)
        # ttk.Button(controls, text="Stop", command=self.stop_video).pack(side="left", padx=5)

        self.video_name_label = ttk.Label(self, text="", font=("Segoe UI", 10, "bold"))
        self.video_name_label.pack(anchor="w", padx=10, pady=(10, 0))

        ttk.Label(self, text="Caption:").pack(anchor="w", padx=10)
        self.caption_text = tk.Text(self, height=10, wrap="word")
        self.caption_text.pack(fill="both", expand=True, padx=10, pady=(0, 10))
        self.caption_text.config(state="disabled")

    # --- Folder/file pickers ---
    def browse_video_folder(self):
        folder = filedialog.askdirectory(title="Select video folder")
        if folder:
            self.video_folder_var.set(folder)

    def browse_caption_file(self):
        file = filedialog.askopenfilename(
            title="Select caption JSONL file",
            filetypes=[("JSON Lines", "*.jsonl"), ("All files", "*.*")],
        )
        if file:
            self.caption_file_var.set(file)

    # --- Data loading ---
    def load_data(self):
        video_folder = self.video_folder_var.get().strip()
        caption_file = self.caption_file_var.get().strip()

        if not os.path.isdir(video_folder):
            messagebox.showerror("Error", "Video folder does not exist.")
            return
        if not os.path.isfile(caption_file):
            messagebox.showerror("Error", "Caption file does not exist.")
            return

        try:
            df = pd.read_json(caption_file, lines=True)
        except ValueError as e:
            messagebox.showerror("Error", f"Failed to parse caption file: {e}")
            return

        if "video_name" not in df.columns:
            messagebox.showerror("Error", "Caption file must contain a 'video_name' column.")
            return

        self.df = df
        self.video_folder = video_folder

        self.video_combo["values"] = list(df["video_name"])
        if len(df):
            self.video_combo.current(0)

        caption_fields = [
            c for c in df.columns
            if c not in NON_CAPTION_COLUMNS and df[c].dtype == object
        ]
        self.caption_field_combo["values"] = caption_fields
        default_field = "detailed_caption" if "detailed_caption" in caption_fields else (
            caption_fields[0] if caption_fields else ""
        )
        self.caption_field_var.set(default_field)

        messagebox.showinfo("Loaded", f"Loaded {len(df)} caption entries.")

    # --- Selection ---
    def play_selected(self):
        name = self.video_choice_var.get()
        if not name:
            return
        matches = self.df[self.df["video_name"] == name]
        if matches.empty:
            messagebox.showerror("Error", "Selected video not found in caption data.")
            return
        self._play_row(matches.iloc[0])

    def play_random(self):
        if self.df is None or self.df.empty:
            return
        for _, row in self.df.sample(frac=1).iterrows():
            if os.path.isfile(os.path.join(self.video_folder, row["video_name"])):
                self.video_choice_var.set(row["video_name"])
                self._play_row(row)
                return
        messagebox.showerror("Error", "No playable video files found in folder.")

    def _play_row(self, row):
        self.current_row = row
        self.update_caption_display()
        path = os.path.join(self.video_folder, row["video_name"])
        if not os.path.isfile(path):
            messagebox.showerror("Error", f"Video file not found: {path}")
            return
        self.video_name_label.config(text=row["video_name"])
        self._start_video(path)

    def update_caption_display(self):
        if self.current_row is None:
            return
        field = self.caption_field_var.get()
        caption = self.current_row.get(field, "") if field else ""
        self.caption_text.config(state="normal")
        self.caption_text.delete("1.0", "end")
        self.caption_text.insert("1.0", str(caption))
        self.caption_text.config(state="disabled")

    # --- Video playback (frame-by-frame, no audio) ---
    def _start_video(self, path):
        self.stop_video()
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            messagebox.showerror("Error", f"Could not open video: {path}")
            self.cap = None
            return
        fps = self.cap.get(cv2.CAP_PROP_FPS) or 25
        self.frame_delay = max(int(1000 / fps), 1)
        total_frames = max(int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT)) - 1, 1)
        self.timeline_scale.config(to=total_frames, state="normal")
        self._set_timeline_position(0)
        self.playing = True
        self.play_pause_btn.config(text="Pause", state="normal")
        self.reset_btn.config(state="normal")
        self._schedule_next_frame()

    def _display_frame(self, frame):
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w = frame.shape[:2]
        scale = min(MAX_VIDEO_WIDTH / w, MAX_VIDEO_HEIGHT / h, 1.0)
        if scale < 1.0:
            frame = cv2.resize(frame, (int(w * scale), int(h * scale)))
        self.current_photo = ImageTk.PhotoImage(image=Image.fromarray(frame))
        self.video_label.config(image=self.current_photo)

    def _set_timeline_position(self, frame_index):
        self.updating_slider = True
        self.timeline_var.set(frame_index)
        self.updating_slider = False

    def _schedule_next_frame(self):
        if not self.playing or self.cap is None:
            return
        ok, frame = self.cap.read()
        if not ok:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            self._set_timeline_position(0)
            self.after(self.frame_delay, self._schedule_next_frame)
            return

        self._display_frame(frame)
        self._set_timeline_position(self.cap.get(cv2.CAP_PROP_POS_FRAMES))

        self.after(self.frame_delay, self._schedule_next_frame)

    def _render_frame_at_current_position(self):
        if self.cap is None:
            return
        ok, frame = self.cap.read()
        if not ok:
            return
        self._display_frame(frame)
        # step back so the displayed frame is replayed (not skipped) when playback resumes
        pos = self.cap.get(cv2.CAP_PROP_POS_FRAMES)
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, max(pos - 1, 0))

    def on_timeline_seek(self, value):
        if self.updating_slider or self.cap is None:
            return
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, float(value))
        if not self.playing:
            self._render_frame_at_current_position()

    def toggle_play(self):
        if self.cap is None:
            return
        self.playing = not self.playing
        self.play_pause_btn.config(text="Pause" if self.playing else "Play")
        if self.playing:
            self._schedule_next_frame()

    def reset_video(self):
        if self.cap is None:
            return
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        self._set_timeline_position(0)
        if not self.playing:
            self._render_frame_at_current_position()

    def stop_video(self):
        self.playing = False
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.play_pause_btn.config(state="disabled", text="Pause")
        self.reset_btn.config(state="disabled")
        self.timeline_scale.config(state="disabled")
        self._set_timeline_position(0)
        self.video_label.config(image="")
        self.current_photo = None

    def on_close(self):
        self.stop_video()
        self.destroy()


if __name__ == "__main__":
    app = VideoCaptionViewer()
    app.protocol("WM_DELETE_WINDOW", app.on_close)
    app.mainloop()

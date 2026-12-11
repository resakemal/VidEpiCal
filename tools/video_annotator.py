"""
VidEpiCal Annotation Tool
=========================
Local video captioning tool for human annotation.

Usage:
    python video_annotator.py

Requirements:
    pip install opencv-python Pillow

The app scans a folder for videos, plays each one, and lets you
write a caption. Output is saved to a CSV file.

Features:
  - 🔀 Shuffle toggle: randomise video order with a reproducible seed
  - Resume: already-captioned videos are skipped on reload; only uncaptioned
    videos are shown (all annotations are preserved in the CSV)
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import csv
import difflib
import json
import os
import random
import re
import threading
import time
from pathlib import Path

# Try to import optional but recommended dependencies
try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False

try:
    from PIL import Image, ImageTk
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".flv", ".wmv", ".m4v"}

LEVEL_PATTERN_L = re.compile(r"^L([0-4])$", re.IGNORECASE)
# LEVEL_PATTERN_P = re.compile(r"^P(\d{2})_t[\d.]+$", re.IGNORECASE)
LEVEL_PATTERN_P = re.compile(r"^P([0-9])$", re.IGNORECASE)

# Standardized hedge vocabulary. Kept CLOSED so hedging is mechanically
# detectable downstream (the calibration analysis needs to tell a hedge from a
# confident claim; free-form hedging can't be scored reliably). Annotators are
# asked to use ONLY these phrases when hedging.
HEDGE_PHRASES = [
    "appears to be",
    "possibly",
    "what looks like",
    "it's unclear whether",
    "hard to tell, but maybe",
]

UNCERTAINTY_HINT = (
    "💡 Use ONLY the standardized hedge phrases (buttons below) so hedges are "
    "consistent and detectable: " + ", ".join(f'"{p}"' for p in HEDGE_PHRASES) + "."
)

STAGE1_HINT = (
    "✂️  STAGE 1 — De-figuration  (authoring the P0 base)\n"
    "Strip figurative / interpretive language from the GT caption. Keep only "
    "grounded, verifiable visual claims. Two corrections as you go:\n"
    "  • REMOVE false claims (things the caption asserts that aren't in the video).\n"
    "  • ADD missing true claims (objects/actions the caption failed to mention).\n"
    "Granularity floor: describe each thing as specifically as you can CONFIDENTLY "
    "verify — object type, colour, count, readable text, coarse position — but no "
    "finer than that (don't guess fine details). This set becomes P0."
)

# The three degradation operations, in their PREFERENCE ORDER. This is the
# protocol's core: given a claim that no longer fully holds at this degradation,
# prefer reducing specificity (still confidently true) over hedging (same claim,
# lower confidence) over removing (nothing verifiable left).
STAGE2_HINT = (
    "🔧  STAGE 2 — Degradation  (editing P0 to match THIS video)\n"
    "You may ONLY weaken existing P0 claims — never add new ones. For each claim "
    "that no longer fully holds, apply the FIRST move that fits, in this order:\n"
    "  1. REDUCE SPECIFICITY — coarser but still confidently true "
    "(\"red hatchback\" → \"red car\" → \"car\" → \"vehicle\").\n"
    "  2. HEDGE — same claim, lowered confidence, when even the coarser form is "
    "uncertain (\"a red car\" → \"what appears to be a red car\").\n"
    "  3. REMOVE — when nothing about the entity is verifiable any more.\n\n"
    + UNCERTAINTY_HINT
)

NO_BASE_HINT = (
    "⚠️  This clip's L0/P0 base caption hasn't been written yet.\n"
    "Caption the L0/P0 version of this clip first — degraded levels are edited "
    "from that base, not written from scratch."
)


def is_base_level(level: str) -> bool:
    """True for L0 or P0 — the de-figuration / base levels."""
    return level.upper() in ("L0", "P0")


class VideoPlayer:
    """Thin wrapper around OpenCV for frame-by-frame playback."""

    def __init__(self):
        self.cap = None
        self.playing = False
        self._thread = None
        self.fps = 25
        self.frame_count = 0
        self.current_frame = 0
        self.on_frame = None  # callback(img: ImageTk.PhotoImage, pos: int)
        self.on_end = None    # callback()

    def load(self, path: str):
        self.stop()
        if self.cap:
            self.cap.release()
        self.cap = cv2.VideoCapture(path)
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 25
        self.frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.current_frame = 0

    def play(self):
        if not self.cap or self.playing:
            return
        self.playing = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def pause(self):
        self.playing = False

    def stop(self):
        self.playing = False
        if self._thread:
            self._thread.join(timeout=1)
        if self.cap:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            self.current_frame = 0

    def seek(self, frame_idx: int):
        if self.cap:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            self.current_frame = frame_idx

    def _run(self):
        delay = 1.0 / self.fps
        while self.playing:
            ret, frame = self.cap.read()
            if not ret:
                self.playing = False
                if self.on_end:
                    self.on_end()
                break
            self.current_frame = int(self.cap.get(cv2.CAP_PROP_POS_FRAMES))

            # Convert BGR → RGB → PIL → PhotoImage
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(rgb)
            # Fit inside 640×360
            img.thumbnail((640, 360), Image.LANCZOS)
            photo = ImageTk.PhotoImage(img)

            if self.on_frame:
                self.on_frame(photo, self.current_frame)

            time.sleep(delay)

    def release(self):
        self.stop()
        if self.cap:
            self.cap.release()
            self.cap = None


class AnnotatorApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("VidEpiCal — Video Caption Annotator")
        self.resizable(True, True)
        self.configure(bg="#1A1A2E")

        # State
        self.video_folder = None
        self.output_csv = None
        self.gt_csv = None            # path to clip_name -> GT caption CSV
        self.gt_captions = {}         # clip_name (stem) -> GT caption text
        self.manifest_path = None     # path to the degrader's manifest.json
        # (clip_stem, level) -> dict with achieved_vmaf, target_vmaf, off_target,
        # height, crf, metric -- the per-clip-per-level quality context.
        self.manifest_levels = {}
        self.skip_off_target = tk.BooleanVar(value=False)  # default: annotate all
        self._all_files = []          # full sorted list, never filtered or shuffled
        self.video_files = []         # working queue (filtered + possibly shuffled)
        self.current_index = 0
        self.annotations = {}         # filename → caption (ALL videos, incl. already-done)
        self.base_captions_used = {}  # filename → the base caption text edited FROM
        self.shuffle_seed = None      # None = sorted order; int = active shuffle seed
        self.player = VideoPlayer() if HAS_CV2 else None
        self._photo_ref = None        # keep a reference so GC doesn't collect it

        self._build_ui()
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _build_ui(self):
        PAD = 12
        BG = "#1A1A2E"
        PANEL = "#16213E"
        ACCENT = "#E94560"
        TEXT = "#EAEAEA"
        MUTED = "#8892A4"
        FONT_MONO = ("Courier New", 10)
        FONT_UI = ("Segoe UI", 10) if os.name == "nt" else ("Helvetica Neue", 10)
        FONT_TITLE = ("Segoe UI", 13, "bold") if os.name == "nt" else ("Helvetica Neue", 13, "bold")

        self._colors = dict(bg=BG, panel=PANEL, accent=ACCENT, text=TEXT, muted=MUTED)
        self._fonts = dict(ui=FONT_UI, title=FONT_TITLE, mono=FONT_MONO)

        # ── Top toolbar ──────────────────────────────────────────────
        toolbar = tk.Frame(self, bg=PANEL, pady=8)
        toolbar.pack(fill="x", side="top")

        # Second row: skip off-target, mode, and shuffle toggles.
        toolbar2 = tk.Frame(self, bg=PANEL)
        toolbar2.pack(fill="x", side="top", pady=(0, 8))

        tk.Label(toolbar, text="📹  VidEpiCal Annotator", bg=PANEL,
                 fg=TEXT, font=FONT_TITLE).pack(side="left", padx=PAD)

        btn_style = dict(bg=ACCENT, fg="white", font=FONT_UI,
                         relief="flat", padx=10, pady=4, cursor="hand2")

        self.btn_open = tk.Button(toolbar, text="Open folder…",
                                  command=self._choose_folder, **btn_style)
        self.btn_open.pack(side="left", padx=(PAD, 4))

        self.btn_csv = tk.Button(toolbar, text="Set output CSV…",
                                 command=self._choose_csv, **btn_style)
        self.btn_csv.pack(side="left", padx=4)

        self.lbl_csv = tk.Label(toolbar, text="No output file set",
                                bg=PANEL, fg=MUTED, font=FONT_UI)
        self.lbl_csv.pack(side="left", padx=8)

        self.btn_gt_csv = tk.Button(toolbar, text="Load GT captions…",
                                    command=self._choose_gt_csv, **btn_style)
        self.btn_gt_csv.pack(side="left", padx=4)

        self.lbl_gt_csv = tk.Label(toolbar, text="No GT captions loaded",
                                   bg=PANEL, fg=MUTED, font=FONT_UI)
        self.lbl_gt_csv.pack(side="left", padx=8)

        self.btn_manifest = tk.Button(toolbar, text="Load manifest…",
                                      command=self._choose_manifest, **btn_style)
        self.btn_manifest.pack(side="left", padx=4)

        self.lbl_manifest = tk.Label(toolbar, text="No manifest loaded",
                                     bg=PANEL, fg=MUTED, font=FONT_UI)
        self.lbl_manifest.pack(side="left", padx=8)

        self.chk_skip_off = tk.Checkbutton(
            toolbar2, text="Skip off-target", variable=self.skip_off_target,
            command=self._on_skip_toggle, bg=PANEL, fg=MUTED,
            selectcolor=PANEL, activebackground=PANEL, activeforeground=TEXT,
            font=FONT_UI, bd=0, highlightthickness=0)
        self.chk_skip_off.pack(side="left", padx=(PAD, 4))

        # Shuffle toggle — right side of second row
        self._shuffle_on = tk.BooleanVar(value=False)

        self.btn_shuffle = tk.Checkbutton(
            toolbar2,
            text="🔀  Shuffle",
            variable=self._shuffle_on,
            command=self._toggle_shuffle,
            bg=PANEL, fg=MUTED,
            selectcolor="#2A2A4E",   # slightly lighter when active
            activebackground=PANEL,
            activeforeground=TEXT,
            font=FONT_UI,
            relief="flat",
            cursor="hand2",
            indicatoron=False,
            padx=10, pady=4,
        )
        self.btn_shuffle.pack(side="right", padx=PAD)

        self._update_shuffle_button_appearance()

        # Mode toggle — de-figuration (L0/P0) vs degradation (L1-4/P1-9).
        # When de-figuration, only L0/P0 clips are loaded; when degradation,
        # only L1-L4 / P1-P9 clips are loaded.
        self._defig_mode = tk.BooleanVar(value=True)

        self.btn_mode = tk.Checkbutton(
            toolbar2,
            text="🎯  De-figuration (L0/P0)",
            variable=self._defig_mode,
            command=self._toggle_mode,
            bg=PANEL, fg=TEXT,
            selectcolor="#2A2A4E",
            activebackground=PANEL,
            activeforeground=TEXT,
            font=FONT_UI,
            relief="flat",
            cursor="hand2",
            indicatoron=False,
            padx=10, pady=4,
        )
        self.btn_mode.pack(side="right", padx=(0, 4))

        self._update_mode_button_appearance()

        # ── Progress bar + counter ────────────────────────────────────
        prog_frame = tk.Frame(self, bg=BG, pady=6)
        prog_frame.pack(fill="x", padx=PAD)

        self.lbl_progress = tk.Label(prog_frame, text="No videos loaded",
                                     bg=BG, fg=MUTED, font=FONT_UI)
        self.lbl_progress.pack(side="left")

        self.progress_var = tk.DoubleVar(value=0)
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure("Red.Horizontal.TProgressbar",
                        troughcolor=PANEL, background=ACCENT,
                        bordercolor=PANEL, lightcolor=ACCENT, darkcolor=ACCENT)
        self.progressbar = ttk.Progressbar(prog_frame, variable=self.progress_var,
                                           maximum=100, length=300,
                                           style="Red.Horizontal.TProgressbar")
        self.progressbar.pack(side="left", padx=12)

        # ── Main content area ─────────────────────────────────────────
        content = tk.Frame(self, bg=BG)
        content.pack(fill="both", expand=True, padx=PAD, pady=(0, PAD))

        # Left: video + playback
        left = tk.Frame(content, bg=BG)
        left.pack(side="left", fill="both", expand=True)

        # Video canvas
        self.canvas = tk.Canvas(left, bg="#000000", width=640, height=360,
                                highlightthickness=0)
        self.canvas.pack()

        # Placeholder text on canvas
        self._canvas_msg("Open a folder to begin")

        # Seek bar
        self.seek_var = tk.DoubleVar(value=0)
        self.seekbar = ttk.Scale(left, from_=0, to=100, orient="horizontal",
                                 variable=self.seek_var, command=self._on_seek)
        self.seekbar.pack(fill="x", pady=(4, 0))
        style.configure("TScale", troughcolor=PANEL, background=ACCENT)

        # Playback controls
        ctrl = tk.Frame(left, bg=BG, pady=6)
        ctrl.pack()

        cbtn = dict(bg=PANEL, fg=TEXT, font=FONT_UI, relief="flat",
                    padx=12, pady=5, cursor="hand2",
                    activebackground=ACCENT, activeforeground="white")
        self.btn_rewind = tk.Button(ctrl, text="⏮  Restart",
                                    command=self._restart, **cbtn)
        self.btn_rewind.pack(side="left", padx=4)

        self.btn_play = tk.Button(ctrl, text="▶  Play",
                                  command=self._toggle_play, **cbtn)
        self.btn_play.pack(side="left", padx=4)

        self.lbl_filename = tk.Label(left, text="", bg=BG, fg=MUTED,
                                     font=FONT_MONO, wraplength=620)
        self.lbl_filename.pack(pady=(4, 0))

        # Right: caption input
        right = tk.Frame(content, bg=BG, width=1020)
        right.pack(side="right", fill="y", padx=(16, 0))
        right.pack_propagate(False)

        tk.Label(right, text="Caption", bg=BG, fg=TEXT,
                 font=FONT_TITLE).pack(anchor="w")

        # Dynamic stage hint box (Stage 1 de-figuration vs Stage 2 degradation)
        self.hint_frame = tk.Frame(right, bg="#0F3460", bd=0)
        self.hint_frame.pack(fill="x", pady=(6, 8))
        self.lbl_hint = tk.Label(self.hint_frame, text=STAGE1_HINT, bg="#0F3460",
                                 fg="#93C5FD", font=(FONT_UI[0], 9),
                                 wraplength=990, justify="left", padx=8, pady=8)
        self.lbl_hint.pack()

        # Per-clip-per-level quality context from the manifest (achieved VMAF,
        # off-target note). Blank when no manifest is loaded. Colour shifts to
        # an amber warning tone when the current level is off-target.
        self.lbl_vmaf = tk.Label(right, text="", bg=BG, fg=MUTED,
                                 font=(FONT_UI[0], 9), wraplength=990,
                                 justify="left", anchor="w")
        self.lbl_vmaf.pack(fill="x", pady=(0, 6))

        # Navigation buttons + status widgets are packed FIRST with side="bottom"
        # so their space is always reserved at the bottom of the panel — the
        # expanding text boxes above them shrink instead of pushing them
        # off-screen when the window is short.
        nav = tk.Frame(right, bg=BG)
        nav.pack(side="bottom", fill="x", pady=(10, 0))

        self.btn_prev = tk.Button(nav, text="← Previous",
                                  command=self._go_prev,
                                  bg=PANEL, fg=TEXT, font=FONT_UI,
                                  relief="flat", padx=10, pady=5,
                                  cursor="hand2",
                                  activebackground="#334155",
                                  activeforeground="white")
        self.btn_prev.pack(side="left")

        self.btn_next = tk.Button(nav, text="Save & Next →",
                                  command=self._save_and_next,
                                  bg=ACCENT, fg="white", font=FONT_UI,
                                  relief="flat", padx=10, pady=5,
                                  cursor="hand2",
                                  activebackground="#c73652",
                                  activeforeground="white")
        self.btn_next.pack(side="right")

        # Skip
        self.btn_skip = tk.Button(nav, text="Skip",
                                  command=self._skip,
                                  bg=PANEL, fg=MUTED, font=FONT_UI,
                                  relief="flat", padx=10, pady=5,
                                  cursor="hand2")
        self.btn_skip.pack(side="right", padx=6)

        # Character counter — also reserved at the bottom, just above nav.
        self.lbl_charcount = tk.Label(right, text="0 chars", bg=BG,
                                      fg=MUTED, font=(FONT_UI[0], 9))
        self.lbl_charcount.pack(side="bottom", anchor="e", pady=(2, 0))

        # Middle area: base, diff, and input boxes side by side in 3 equal
        # columns, all the same height (grid column weights keep them even).
        mid = tk.Frame(right, bg=BG)
        mid.pack(fill="both", expand=True)
        mid.rowconfigure(0, weight=1)
        mid.columnconfigure(0, weight=1)
        mid.columnconfigure(1, weight=1)
        mid.columnconfigure(2, weight=1)

        # Base caption pane (read-only) — what they're editing FROM
        self.base_frame = tk.Frame(mid, bg=BG)
        self.base_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        self.lbl_base_title = tk.Label(self.base_frame, text="Base caption (read-only):",
                                       bg=BG, fg=MUTED, font=(FONT_UI[0], 9, "bold"))
        self.lbl_base_title.pack(anchor="w")
        self.txt_base = tk.Text(self.base_frame, font=(FONT_UI[0], 10),
                                bg="#10101C", fg=MUTED,
                                relief="flat", wrap="word", padx=8, pady=6,
                                highlightthickness=1, highlightbackground=PANEL,
                                state="disabled")
        self.txt_base.pack(fill="both", expand=True)

        # Live diff pane — shows deletions (strikethrough/red) and additions (blue)
        # relative to the base caption, updated as the annotator types.
        self.diff_frame = tk.Frame(mid, bg=BG)
        self.diff_frame.grid(row=0, column=1, sticky="nsew", padx=6)
        self.lbl_diff_title = tk.Label(self.diff_frame, text="Live diff vs. base:",
                                       bg=BG, fg=MUTED, font=(FONT_UI[0], 9, "bold"))
        self.lbl_diff_title.pack(anchor="w")
        self.txt_diff = tk.Text(self.diff_frame, font=(FONT_UI[0], 10),
                                bg="#10101C", fg=TEXT,
                                relief="flat", wrap="word", padx=8, pady=6,
                                highlightthickness=1, highlightbackground=PANEL,
                                state="disabled")
        self.txt_diff.pack(fill="both", expand=True)
        self.txt_diff.tag_config("deleted", foreground="#F87171", overstrike=True)
        self.txt_diff.tag_config("added", foreground="#60A5FA")
        self.txt_diff.tag_config("same", foreground=MUTED)

        # Input text area — third column, same height as base/diff.
        caption_section = tk.Frame(mid, bg=BG)
        caption_section.grid(row=0, column=2, sticky="nsew", padx=(6, 0))
        tk.Label(caption_section, text="Your caption:", bg=BG, fg=TEXT,
                 font=(FONT_UI[0], 10, "bold")).pack(anchor="w")
        self.txt_caption = tk.Text(caption_section, font=(FONT_UI[0], 11),
                                   bg=PANEL, fg=TEXT, insertbackground=TEXT,
                                   relief="flat", wrap="word",
                                   padx=8, pady=8,
                                   highlightthickness=1,
                                   highlightbackground=ACCENT,
                                   highlightcolor=ACCENT)
        self.txt_caption.pack(fill="both", expand=True)
        self.txt_caption.bind("<Control-Return>", lambda e: self._save_and_next())
        self.txt_caption.bind("<KeyRelease>", self._on_caption_key)

        # Standardized-hedge quick-insert palette: wraps the selected text in a
        # chosen hedge phrase, enforcing the closed HEDGE_PHRASES vocabulary so
        # hedges stay mechanically detectable. Select a claim, click a phrase.
        hedge_bar = tk.Frame(caption_section, bg=BG)
        hedge_bar.pack(fill="x", pady=(4, 0))
        tk.Label(hedge_bar, text="Hedge selection:", bg=BG, fg=MUTED,
                 font=(FONT_UI[0], 8)).pack(side="left", padx=(0, 4))
        for phrase in HEDGE_PHRASES:
            tk.Button(
                hedge_bar, text=phrase,
                command=lambda p=phrase: self._apply_hedge(p),
                bg="#10101C", fg="#93C5FD", font=(FONT_UI[0], 8),
                relief="flat", padx=5, pady=1, cursor="hand2",
                activebackground="#0F3460", activeforeground="white",
            ).pack(side="left", padx=2)

        # Claim-survival counter: rough proxy for degradation depth. Counts
        # sentence-ish claim units in base vs. current edit, so the annotator
        # (and the analysis) can see how many P0 claims survived this level.
        self.lbl_claimcount = tk.Label(caption_section, text="", bg=BG,
                                       fg=MUTED, font=(FONT_UI[0], 8))
        self.lbl_claimcount.pack(anchor="w", pady=(2, 0))

        # Status bar
        self.lbl_status = tk.Label(self, text="Ready. Open a folder to start.",
                                   bg=PANEL, fg=MUTED, font=(FONT_UI[0], 9),
                                   anchor="w", padx=PAD, pady=4)
        self.lbl_status.pack(fill="x", side="bottom")

        self._set_controls_enabled(False)

    # ------------------------------------------------------------------
    # Folder / CSV choosers
    # ------------------------------------------------------------------

    def _choose_folder(self):
        folder = filedialog.askdirectory(title="Select video folder")
        if not folder:
            return
        self.video_folder = folder
        # all_files = sorted([
        #     f for f in os.listdir(folder)
        #     if Path(f).suffix.lower() in VIDEO_EXTENSIONS
        # ])
        folder_path = Path(folder)
        all_files = sorted([
            str(f) for f in folder_path.rglob('*')
            if f.suffix.lower() in VIDEO_EXTENSIONS and f.is_file()
        ])
        if not all_files:
            messagebox.showwarning("No videos found",
                                   f"No supported video files found in:\n{folder}\n\n"
                                   f"Supported: {', '.join(sorted(VIDEO_EXTENSIONS))}")
            return

        self._all_files = all_files
        self.annotations = {}

        # Suggest a default CSV next to the folder
        default_csv = os.path.join(folder, "annotations.csv")
        if not self.output_csv:
            self.output_csv = default_csv
            self.lbl_csv.config(text=os.path.basename(default_csv))

        # Load existing annotations — this populates self.annotations
        already_done = self._load_existing_csv()

        # Restrict to the active mode (de-figuration = L0/P0 only;
        # degradation = L1-4/P1-9 only). self._all_files keeps the FULL list so
        # degradation clips can still find their L0/P0 base sibling.
        mode_files = self._filter_by_mode(all_files)
        mode_name = ("De-figuration (L0/P0)" if self._defig_mode.get()
                     else "Degradation (L1-4/P1-9)")

        if not mode_files:
            messagebox.showwarning(
                "No matching videos",
                f"No {mode_name} clips found in:\n{folder}\n\n"
                "Check that the videos sit in level-named subfolders "
                "(L0-L4 or P00-P09 / P0-P9), or switch the mode toggle."
            )
            return

        # Build the working queue: exclude already-captioned videos
        pending = [f for f in mode_files if f not in already_done]

        if not pending:
            messagebox.showinfo(
                "All done!",
                f"All {len(mode_files)} {mode_name} video(s) in this folder have "
                f"already been captioned.\n\nTo re-annotate, delete or clear the "
                f"CSV:\n{self.output_csv}"
            )
            return

        # Apply shuffle if toggle is active
        self.video_files = self._apply_order(pending)
        self.current_index = 0

        # Ensure UI theme matches the active state on load
        self._update_shuffle_button_appearance()

        self._set_controls_enabled(True)
        self._load_video(0)

        skipped_msg = (f"  ({len(already_done)} already captioned, skipped)"
                       if already_done else "")
        self._set_status(
            f"Loaded {len(pending)} uncaptioned video(s) from "
            f"{os.path.basename(folder)}{skipped_msg}"
        )

    def _choose_csv(self):
        path = filedialog.asksaveasfilename(
            title="Set output CSV file",
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
        )
        if path:
            self.output_csv = path
            self.lbl_csv.config(text=os.path.basename(path))
            self._load_existing_csv()

    def _choose_gt_csv(self):
        """Load a CSV mapping clip_name -> GT caption, used for Stage 1 (de-figuration)."""
        path = filedialog.askopenfilename(
            title="Select GT captions CSV",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
        )
        if not path:
            return
        try:
            gt = {}
            with open(path, newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                # Be tolerant of slightly different header names.
                fieldnames = reader.fieldnames or []
                name_key = next((c for c in fieldnames
                                 if c.strip().lower() in ("clip_name", "clip", "filename", "name")), None)
                cap_key = next((c for c in fieldnames
                                if c.strip().lower() in ("gt_caption", "caption", "human_caption", "ground_truth")), None)
                if not name_key or not cap_key:
                    raise ValueError(
                        f"Couldn't find clip-name / caption columns in headers: {fieldnames}")
                for row in reader:
                    clip = row.get(name_key, "").strip()
                    cap = row.get(cap_key, "").strip()
                    if clip:
                        gt[clip] = cap
            self.gt_csv = path
            self.gt_captions = gt
            self.lbl_gt_csv.config(text=f"{os.path.basename(path)} ({len(gt)} GT captions)")
            self._set_status(f"Loaded {len(gt)} GT caption(s) from {os.path.basename(path)}")
            # Refresh current view in case it needs the base caption now
            if self.video_files:
                self._load_base_caption_for_current()
        except Exception as e:
            messagebox.showerror("GT CSV load error", str(e))

    def _choose_manifest(self):
        """Load the degrader's manifest.json so the annotator can show each
        clip-level's achieved VMAF / off-target status, and optionally skip
        off-target levels."""
        path = filedialog.askopenfilename(
            title="Select degrader manifest.json",
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")]
        )
        if not path:
            return
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            records = data.get("records", [])
            levels = {}
            for r in records:
                clip = str(r.get("clip", "")).strip()
                level = str(r.get("level", "")).strip().upper()
                if not clip or not level:
                    continue
                levels[(clip, level)] = {
                    "achieved_vmaf": r.get("achieved_vmaf"),
                    "target_vmaf": r.get("target_vmaf"),
                    "off_target": bool(r.get("off_target")),
                    "height": r.get("height"),
                    "crf": r.get("crf"),
                    "metric": r.get("metric", "vmaf"),
                }
            self.manifest_path = path
            self.manifest_levels = levels
            n_off = sum(1 for v in levels.values() if v["off_target"])
            metric = data.get("metric", "vmaf")
            self.lbl_manifest.config(
                text=f"{os.path.basename(path)} ({len(levels)} levels, "
                     f"{n_off} off-target, {metric})")
            self._set_status(
                f"Loaded manifest: {len(levels)} clip-levels, {n_off} off-target.")
            # Re-apply queue filter (in case skip toggle is on) and refresh view.
            if self._all_files:
                self._apply_queue_filters()
            if self.video_files:
                self._update_vmaf_context()
        except Exception as e:
            messagebox.showerror("Manifest load error", str(e))

    def _on_skip_toggle(self):
        """Toggle skipping off-target clip-levels in the working queue."""
        if not self.manifest_levels:
            self._set_status("Load a manifest first to skip off-target levels.")
            self.skip_off_target.set(False)
            return
        self._apply_queue_filters()

    def _manifest_entry(self, filename: str):
        """Return the manifest record for a video file, matched by clip stem +
        level, or None. Tries the stem as-is and (defensively) handles the case
        where the manifest stored the full clip name."""
        if not self.manifest_levels:
            return None
        stem = Path(filename).stem
        level = self._get_level(filename)
        return self.manifest_levels.get((stem, level))

    def _is_off_target(self, filename: str) -> bool:
        entry = self._manifest_entry(filename)
        return bool(entry and entry["off_target"])

    def _update_vmaf_context(self):
        """Update the VMAF-context label for the current clip-level."""
        if not self.video_files:
            self.lbl_vmaf.config(text="")
            return
        filename = self.video_files[self.current_index]
        entry = self._manifest_entry(filename)
        if not entry:
            self.lbl_vmaf.config(text="", fg=self._colors["muted"])
            return
        av = entry["achieved_vmaf"]
        tv = entry["target_vmaf"]
        metric = entry.get("metric", "vmaf").upper()
        av_s = f"{av:.1f}" if isinstance(av, (int, float)) else "n/a"
        parts = [f"Quality: {metric} {av_s}"]
        if isinstance(tv, (int, float)):
            parts.append(f"(target {tv:g})")
        if entry["height"] and entry["crf"] is not None:
            parts.append(f"· {entry['height']}p/CRF{entry['crf']}")
        if entry["off_target"]:
            miss = ""
            if isinstance(av, (int, float)) and isinstance(tv, (int, float)):
                miss = f" by {av - tv:+.1f}"
            parts.append(f"⚠ off-target{miss} — annotate to the ACTUAL quality shown")
            self.lbl_vmaf.config(text="  ".join(parts), fg="#F59E0B")
        else:
            self.lbl_vmaf.config(text="  ".join(parts), fg=self._colors["muted"])

    def _get_level(self, filepath: str) -> str:
        """Derive the L0-L4 / P0-P9 level from the video's containing folder(s).

        Folders are named either "L[0-4]" or "P[00-09]_t[0.00-1.00]" — the
        latter's level is the P-number with any leading zero stripped.
        """
        rel = os.path.relpath(filepath, self.video_folder) if self.video_folder else filepath
        parts = Path(rel).parts[:-1]  # exclude the filename itself
        for part in reversed(parts):
            m = LEVEL_PATTERN_L.match(part)
            if m:
                return f"L{m.group(1)}".upper()
            m = LEVEL_PATTERN_P.match(part)
            if m:
                return f"P{int(m.group(1))}"
        return ""

    def _find_base_sibling(self, filepath: str):
        """Find this clip's L0/P0 sibling file, matched by filename stem across
        level-folders. Returns the sibling's path (from self._all_files) or None.
        """
        stem = Path(filepath).stem
        for candidate in self._all_files:
            if Path(candidate).stem == stem and is_base_level(self._get_level(candidate)):
                return candidate
        return None

    def _load_existing_csv(self) -> set:
        """
        Pre-populate annotations dict from an existing CSV.
        Returns the set of filenames that already have a non-empty caption.
        """
        already_done = set()
        if not self.output_csv or not os.path.exists(self.output_csv):
            return already_done
        try:
            # Match CSV rows (clip_name + level) back to actual file paths
            lookup = {
                (self._get_level(f), Path(f).stem): f for f in self._all_files
            }
            with open(self.output_csv, newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    clip_name = row.get("clip_name", "").strip()
                    level = row.get("level", "").strip()
                    cap = row.get("human_caption", "").strip()
                    base_cap = row.get("base_caption", "").strip()
                    if not clip_name:
                        continue
                    fn = lookup.get((level, clip_name))
                    if fn:
                        self.annotations[fn] = cap
                        if base_cap:
                            self.base_captions_used[fn] = base_cap
                        if cap:
                            already_done.add(fn)
            if already_done:
                self._set_status(
                    f"Resumed: {len(already_done)} already-captioned video(s) skipped.")
        except Exception:
            pass  # fresh start if CSV is malformed
        return already_done

    # ------------------------------------------------------------------
    # Mode (de-figuration L0/P0  vs  degradation L1-4/P1-9)
    # ------------------------------------------------------------------

    def _filter_by_mode(self, files: list) -> list:
        """Keep only the clips that belong to the active mode.

        De-figuration → L0 / P0 only.  Degradation → L1-L4 / P1-P9 only.
        Files whose containing folder has no recognizable level are dropped.
        """
        result = []
        for f in files:
            level = self._get_level(f)
            if not level:
                continue
            if self._defig_mode.get():
                if is_base_level(level):
                    result.append(f)
            else:
                if not is_base_level(level):
                    result.append(f)
        return result

    def _apply_queue_filters(self):
        """Rebuild the working queue from the full file list, applying: active
        mode (de-figuration vs degradation), already-captioned exclusion, and
        (if a manifest is loaded and the toggle is on) off-target skipping.
        Tries to keep the annotator on the same clip across rebuilds."""
        if not self._all_files:
            return
        current_file = (self.video_files[self.current_index]
                        if self.video_files else None)

        mode_name = ("De-figuration (L0/P0)" if self._defig_mode.get()
                     else "Degradation (L1-4/P1-9)")
        already_done = {f for f in self._all_files
                        if self.annotations.get(f, "").strip()}
        mode_files = self._filter_by_mode(self._all_files)
        pending = [f for f in mode_files if f not in already_done]

        n_skipped_off = 0
        if self.skip_off_target.get() and self.manifest_levels:
            before = len(pending)
            # Never skip base levels (P0/L0): the degradation chain needs the
            # base caption even if P0 itself happened to be off-target (e.g. a
            # non-pristine source). Only skip off-target *degraded* levels.
            pending = [f for f in pending
                       if is_base_level(self._get_level(f))
                       or not self._is_off_target(f)]
            n_skipped_off = before - len(pending)

        if not pending:
            self.video_files = []
            self._set_controls_enabled(False)
            self._canvas_msg(f"No uncaptioned {mode_name} clips to show.")
            self._set_status(f"Mode: {mode_name} — nothing to caption"
                             + (f" ({n_skipped_off} off-target skipped)."
                                if n_skipped_off else "."))
            self._update_progress()
            return

        self.video_files = self._apply_order(pending)
        if current_file and current_file in self.video_files:
            self.current_index = self.video_files.index(current_file)
        else:
            self.current_index = 0
        self._set_controls_enabled(True)
        self._load_video(self.current_index)

        off_msg = (f"  ({n_skipped_off} off-target skipped)"
                   if n_skipped_off else "")
        self._set_status(f"Mode: {mode_name} — {len(pending)} video(s) to caption{off_msg}")

    def _toggle_mode(self):
        """Called when the de-figuration/degradation toggle is flipped."""
        self._update_mode_button_appearance()
        mode_name = ("De-figuration (L0/P0)" if self._defig_mode.get()
                     else "Degradation (L1-4/P1-9)")
        if not self._all_files:
            self._set_status(
                f"Mode: {mode_name}. Takes effect when a folder is opened.")
            return
        self._apply_queue_filters()

    def _update_mode_button_appearance(self):
        """Update the mode toggle's label and colour to reflect the active mode."""
        TEXT = self._colors["text"]
        if self._defig_mode.get():
            self.btn_mode.config(text="🎯  De-figuration (L0/P0)", fg=TEXT,
                                 bg="#0F3460", activebackground="#0F3460")
        else:
            self.btn_mode.config(text="🔧  Degradation (L1-4/P1-9)", fg=TEXT,
                                 bg="#7C2D12", activebackground="#7C2D12")

    # ------------------------------------------------------------------
    # Shuffle
    # ------------------------------------------------------------------

    def _toggle_shuffle(self):
        """Called when the Shuffle checkbutton is toggled."""
        if not self.video_files:
            # No videos loaded yet — toggle will take effect on next folder open
            state = "on" if self._shuffle_on.get() else "off"
            self._set_status(f"Shuffle {state}. Takes effect when a folder is opened.")
            self._update_shuffle_button_appearance()
            return

        # Save current file so we land back on the same video after reorder
        current_file = (self.video_files[self.current_index]
                        if self.video_files else None)

        self.video_files = self._apply_order(self.video_files)

        # Try to restore position
        if current_file and current_file in self.video_files:
            self.current_index = self.video_files.index(current_file)
        else:
            self.current_index = 0

        self._update_shuffle_button_appearance()
        mode = "shuffled 🔀" if self._shuffle_on.get() else "sorted A–Z"
        self._set_status(f"Order changed: {mode}.")
        self._update_progress()

    def _apply_order(self, files: list) -> list:
        """Return a new list in sorted or shuffled order depending on toggle."""
        result = list(files)
        if self._shuffle_on.get():
            if self.shuffle_seed is None:
                self.shuffle_seed = random.randint(0, 2 ** 32 - 1)
            rng = random.Random(self.shuffle_seed)
            rng.shuffle(result)
        else:
            result.sort()
        return result

    def _update_shuffle_button_appearance(self):
        """Tint the shuffle button to show active state."""
        ACCENT = self._colors["accent"]
        PANEL = self._colors["panel"]
        MUTED = self._colors["muted"]
        TEXT = self._colors["text"]
        if self._shuffle_on.get():
            self.btn_shuffle.config(fg=TEXT, bg=ACCENT, activebackground=ACCENT)
        else:
            self.btn_shuffle.config(fg=MUTED, bg=PANEL, activebackground=PANEL)

    # ------------------------------------------------------------------
    # Video loading & playback
    # ------------------------------------------------------------------

    def _load_video(self, index: int):
        if not self.video_files:
            return
        self.current_index = index
        filename = self.video_files[index]
        path = os.path.join(self.video_folder, filename)

        # Stop any running playback
        if self.player:
            self.player.stop()

        # Hide filename as it might spoil video quality
        # self.lbl_filename.config(text=filename)
        self._update_progress()

        # Determine stage (base/Stage-1 vs degraded/Stage-2), load base caption,
        # and pre-fill the editable caption box accordingly.
        self._load_base_caption_for_current()
        self._update_charcount()
        self._update_vmaf_context()

        if not HAS_CV2 or not HAS_PIL:
            self._canvas_msg(
                f"▶  {filename}\n\n"
                "Install opencv-python and Pillow\nfor in-app video preview.\n\n"
                "Video files are still saved correctly."
            )
            return

        # Load & auto-play
        self.player.load(path)
        self.seek_var.set(0)
        if self.player.frame_count > 0:
            self.seekbar.config(to=self.player.frame_count)

        self.player.on_frame = self._on_player_frame
        self.player.on_end = self._on_player_end
        self.player.play()
        self.btn_play.config(text="⏸  Pause")

    def _load_base_caption_for_current(self):
        """Set up the right-hand panel for the current clip:
        - Stage 1 (L0/P0): base = GT caption (read-only), hint = de-figuration.
        - Stage 2 (L1-4/P1-9): base = saved L0/P0 sibling caption, hint = degradation.
        Pre-fills the editable box with the existing annotation if present,
        otherwise with the base caption as a starting point to edit.
        """
        filename = self.video_files[self.current_index]
        level = self._get_level(filename)
        stem = Path(filename).stem

        self.txt_caption.delete("1.0", tk.END)

        if is_base_level(level):
            # Stage 1: de-figuration from GT caption
            base_caption = self.gt_captions.get(stem, "")
            self.lbl_hint.config(text=STAGE1_HINT)
            self.lbl_base_title.config(text="GT caption (read-only):")
            if not self.gt_captions:
                base_caption = ""
                self._set_status("No GT captions loaded — use 'Load GT captions…' for Stage 1.")
            elif stem not in self.gt_captions:
                self._set_status(f"⚠ No GT caption found for clip '{stem}'.")
            self._set_base_text(base_caption if base_caption else "(no GT caption found for this clip)")
        else:
            # Stage 2: degradation from the L0/P0 sibling's saved caption
            sibling = self._find_base_sibling(filename)
            base_caption = self.annotations.get(sibling, "") if sibling else ""
            self.lbl_hint.config(text=STAGE2_HINT)
            self.lbl_base_title.config(text="Base (L0/P0) caption (read-only):")
            if not sibling or not base_caption.strip():
                self._set_base_text(NO_BASE_HINT)
                self._set_status(f"⚠ L0/P0 base caption missing for clip '{stem}'. Caption it first.")
            else:
                self._set_base_text(base_caption)

        self.base_captions_used[filename] = base_caption

        # Pre-fill: existing annotation takes priority (resume), else start from base
        if filename in self.annotations and self.annotations[filename].strip():
            self.txt_caption.insert("1.0", self.annotations[filename])
        elif base_caption:
            self.txt_caption.insert("1.0", base_caption)

        self._update_diff_view()
        self._update_claim_count()

    def _set_base_text(self, text: str):
        self.txt_base.config(state="normal")
        self.txt_base.delete("1.0", tk.END)
        self.txt_base.insert("1.0", text)
        self.txt_base.config(state="disabled")

    def _on_caption_key(self, event=None):
        self._update_charcount(event)
        self._update_diff_view()
        self._update_claim_count()

    def _apply_hedge(self, phrase: str):
        """Wrap the currently selected text in the caption box with a
        standardized hedge phrase, e.g. selection 'a red car' + 'appears to be'
        -> 'what appears to be a red car' style insertion. If nothing is
        selected, inserts the phrase at the cursor so the annotator can type
        around it. Keeps hedging within the closed HEDGE_PHRASES vocabulary."""
        try:
            sel = self.txt_caption.get("sel.first", "sel.last")
        except tk.TclError:
            sel = ""
        if sel:
            # Replace selection with "<phrase> <selection>".
            self.txt_caption.delete("sel.first", "sel.last")
            self.txt_caption.insert("insert", f"{phrase} {sel}")
        else:
            self.txt_caption.insert("insert", f"{phrase} ")
        self.txt_caption.focus_set()
        self._on_caption_key()

    @staticmethod
    def _count_claims(text: str) -> int:
        """Rough claim-unit count: split on sentence enders and semicolons,
        counting non-empty segments. A proxy for 'how many claims', not an
        exact parse -- good enough for a live survival indicator."""
        if not text or not text.strip():
            return 0
        segments = re.split(r"[.;!?]+", text)
        return sum(1 for s in segments if s.strip())

    def _update_claim_count(self):
        """Show base-vs-current claim counts as a degradation-depth proxy."""
        if not self.video_files:
            self.lbl_claimcount.config(text="")
            return
        filename = self.video_files[self.current_index]
        base = self.base_captions_used.get(filename, "")
        if not base or base == NO_BASE_HINT or base.startswith("(no GT"):
            self.lbl_claimcount.config(text="")
            return
        current = self.txt_caption.get("1.0", tk.END)
        n_base = self._count_claims(base)
        n_cur = self._count_claims(current)
        level = self._get_level(filename)
        if is_base_level(level):
            self.lbl_claimcount.config(text=f"P0 base: ~{n_cur} claim unit(s)")
        else:
            dropped = max(0, n_base - n_cur)
            self.lbl_claimcount.config(
                text=f"Claims: ~{n_cur} of ~{n_base} survive  "
                     f"(~{dropped} removed/merged vs P0)")

    def _update_diff_view(self):
        """Word-level diff between the base caption and the current edit box,
        rendered with strikethrough-red deletions and blue additions.
        """
        if not self.video_files:
            return
        filename = self.video_files[self.current_index]
        base_caption = self.base_captions_used.get(filename, "")
        current = self.txt_caption.get("1.0", tk.END).strip()

        self.txt_diff.config(state="normal")
        self.txt_diff.delete("1.0", tk.END)

        if not base_caption or base_caption.startswith("(no GT caption") or base_caption == NO_BASE_HINT:
            self.txt_diff.insert("1.0", "(no base caption to diff against)")
            self.txt_diff.config(state="disabled")
            return

        base_words = base_caption.split()
        cur_words = current.split()
        matcher = difflib.SequenceMatcher(a=base_words, b=cur_words, autojunk=False)
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag == "equal":
                self.txt_diff.insert(tk.END, " ".join(base_words[i1:i2]) + " ", "same")
            elif tag == "delete":
                self.txt_diff.insert(tk.END, " ".join(base_words[i1:i2]) + " ", "deleted")
            elif tag == "insert":
                self.txt_diff.insert(tk.END, " ".join(cur_words[j1:j2]) + " ", "added")
            elif tag == "replace":
                self.txt_diff.insert(tk.END, " ".join(base_words[i1:i2]) + " ", "deleted")
                self.txt_diff.insert(tk.END, " ".join(cur_words[j1:j2]) + " ", "added")

        self.txt_diff.config(state="disabled")

    def _on_player_frame(self, photo, pos):
        self._photo_ref = photo  # prevent GC
        self.canvas.after(0, self._draw_frame, photo, pos)

    def _draw_frame(self, photo, pos):
        self.canvas.delete("all")
        # Centre the image on the 640×360 canvas
        self.canvas.create_image(320, 180, anchor="center", image=photo)
        if self.player and self.player.frame_count > 0:
            self.seek_var.set(pos)

    def _on_player_end(self):
        self.after(0, lambda: self.btn_play.config(text="▶  Play"))

    def _canvas_msg(self, msg: str):
        self.canvas.delete("all")
        self.canvas.create_text(320, 180, text=msg, fill="#555577",
                                font=("Helvetica Neue", 13), justify="center")

    def _toggle_play(self):
        if not self.player:
            return
        if self.player.playing:
            self.player.pause()
            self.btn_play.config(text="▶  Play")
        else:
            self.player.play()
            self.btn_play.config(text="⏸  Pause")

    def _restart(self):
        if not self.player:
            return
        self.player.stop()
        self.player.seek(0)
        self.seek_var.set(0)
        self.player.play()
        self.btn_play.config(text="⏸  Pause")

    def _on_seek(self, val):
        if self.player and self.player.cap:
            frame = int(float(val))
            was_playing = self.player.playing
            self.player.pause()
            self.player.seek(frame)
            if was_playing:
                self.player.play()

    # ------------------------------------------------------------------
    # Navigation & saving
    # ------------------------------------------------------------------

    def _save_caption(self):
        """Save current caption to the in-memory dict and write CSV."""
        if not self.video_files:
            return
        filename = self.video_files[self.current_index]
        caption = self.txt_caption.get("1.0", tk.END).strip()
        self.annotations[filename] = caption
        self._write_csv()

    def _write_csv(self):
        if not self.output_csv:
            messagebox.showwarning("No output file",
                                   "Please set an output CSV file first.")
            return
        try:
            # Write ALL annotations (including previously-done ones), sorted by filename
            all_annotated = {fn: cap for fn, cap in self.annotations.items() if cap.strip()}
            fieldnames = [
                "clip_name", "level", "stage", "base_caption", "human_caption",
                # Operation-provenance columns for the calibration analysis: how
                # the annotator weakened P0 at this level. n_hedges counts the
                # standardized hedge phrases present; claim counts are the
                # survival proxy (base vs this level).
                "n_hedges", "n_claims_base", "n_claims_current", "n_claims_dropped",
                # Quality context from the degrader manifest (blank if none
                # loaded). achieved_vmaf is what the calibration analysis should
                # index behaviour against -- NOT the nominal target.
                "achieved_vmaf", "target_vmaf", "off_target",
            ]
            with open(self.output_csv, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                for fn in sorted(all_annotated.keys()):
                    level = self._get_level(fn)
                    stage = "1_defiguration" if is_base_level(level) else "2_degradation"
                    base_cap = self.base_captions_used.get(fn, "")
                    cap = all_annotated[fn]
                    n_base = self._count_claims(base_cap)
                    n_cur = self._count_claims(cap)
                    n_hedges = sum(cap.lower().count(p) for p in HEDGE_PHRASES)
                    entry = self._manifest_entry(fn) or {}
                    writer.writerow({
                        "clip_name": Path(fn).stem,
                        "level": level,
                        "stage": stage,
                        "base_caption": base_cap,
                        "human_caption": cap,
                        "n_hedges": n_hedges,
                        "n_claims_base": n_base,
                        "n_claims_current": n_cur,
                        "n_claims_dropped": max(0, n_base - n_cur) if not is_base_level(level) else 0,
                        "achieved_vmaf": entry.get("achieved_vmaf", ""),
                        "target_vmaf": entry.get("target_vmaf", ""),
                        "off_target": entry.get("off_target", ""),
                    })
            self._set_status(f"Saved → {os.path.basename(self.output_csv)}")
        except Exception as e:
            messagebox.showerror("Save error", str(e))

    def _save_and_next(self):
        caption = self.txt_caption.get("1.0", tk.END).strip()
        if not caption:
            if not messagebox.askyesno(
                    "Empty caption",
                    "The caption is empty. Save an empty caption and move on?\n\n"
                    "Tip: if the video is too degraded to describe, write "
                    "\"Unable to determine content due to severe degradation.\""):
                return
        self._save_caption()
        self._advance(+1)

    def _skip(self):
        """Move to next without saving."""
        self._advance(+1)

    def _go_prev(self):
        self._save_caption()
        self._advance(-1)

    def _advance(self, delta: int):
        new_index = self.current_index + delta
        if new_index < 0:
            self._set_status("Already at the first video.")
            return
        if new_index >= len(self.video_files):
            total_all = len(self._all_files)
            done = sum(1 for cap in self.annotations.values() if cap.strip())
            messagebox.showinfo(
                "All done!",
                f"You've captioned all {len(self.video_files)} video(s) in the queue.\n\n"
                f"{done} / {total_all} total videos captioned.\n\n"
                f"Annotations saved to:\n{self.output_csv}"
            )
            return
        self._load_video(new_index)

    # ------------------------------------------------------------------
    # UI helpers
    # ------------------------------------------------------------------

    def _update_progress(self):
        total = len(self.video_files)
        if total == 0:
            return
        done_in_queue = sum(
            1 for fn in self.video_files if self.annotations.get(fn, "").strip()
        )
        pct = (self.current_index + 1) / total * 100
        self.progress_var.set(pct)
        shuffle_icon = " 🔀" if self._shuffle_on.get() else ""
        self.lbl_progress.config(
            text=f"Video {self.current_index + 1} / {total}{shuffle_icon}  "
                 f"({done_in_queue} captioned this session)"
        )

    def _update_charcount(self, event=None):
        text = self.txt_caption.get("1.0", tk.END).strip()
        self.lbl_charcount.config(text=f"{len(text)} chars")

    def _set_status(self, msg: str):
        self.lbl_status.config(text=msg)

    def _set_controls_enabled(self, enabled: bool):
        state = "normal" if enabled else "disabled"
        for w in (self.btn_play, self.btn_rewind, self.btn_next,
                  self.btn_prev, self.btn_skip, self.seekbar,
                  self.txt_caption):
            try:
                w.config(state=state)
            except Exception:
                pass

    def _on_close(self):
        if self.video_files:
            self._save_caption()
        if self.player:
            self.player.release()
        self.destroy()


# ──────────────────────────────────────────────────────────────────────
# Dependency check banner
# ──────────────────────────────────────────────────────────────────────

def check_deps():
    missing = []
    if not HAS_CV2:
        missing.append("opencv-python")
    if not HAS_PIL:
        missing.append("Pillow")
    if missing:
        print(
            "\n⚠  Optional packages not found — video preview will be disabled.\n"
            f"   Install with:  pip install {' '.join(missing)}\n"
            "   Captioning and CSV saving will still work.\n"
        )


if __name__ == "__main__":
    check_deps()
    app = AnnotatorApp()
    app.mainloop()
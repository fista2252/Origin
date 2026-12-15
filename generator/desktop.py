"""Run the ORIGIN model generator from a desktop window."""

import argparse
import csv
from datetime import datetime
import os
from pathlib import Path
from queue import Empty, Queue
import re
import subprocess
import sys
from threading import Thread
import tkinter as tk
from tkinter import filedialog, ttk


ROOT = Path(__file__).resolve().parent
PRESETS = {
    "Digits": ("benchmarks/digits_support.csv", "target", "classification", "benchmarks/digits_blind.csv"),
    "Airfoil": ("benchmarks/airfoil_support.csv", "target", "regression", "benchmarks/airfoil_blind.csv"),
    "Resistor": ("examples/resistor_train.csv", "voltage_v", "regression", "examples/resistor_input.csv"),
}
TASKS = ("Classification", "Regression")
ENGINES = ("ORIGIN", "Opus")
CSV_FILES = (("CSV files", "*.csv"), ("All files", "*.*"))


def run_python(script, *arguments):
    environment = os.environ.copy()
    environment["PYTHONUTF8"] = "1"
    environment.setdefault("OPENBLAS_NUM_THREADS", "1")
    result = subprocess.run(
        [sys.executable, str(script), *map(str, arguments)],
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        env=environment,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if result.returncode:
        raise RuntimeError((result.stderr or result.stdout).strip() or f"Python exited with code {result.returncode}.")
    return result.stdout.strip()


def generate(data, target, task, engine, destination, prediction_input=None, progress=None):
    summary = run_python(
        ROOT / "origin.py", "train", "--data", data, "--target", target,
        "--task", task, "--engine", engine, "--out", destination,
    )
    if prediction_input is not None:
        if progress is not None:
            progress("Model saved. Writing predictions…")
        run_python(
            destination / "model.py", "--data", prediction_input,
            "--out", destination / "predictions.csv",
        )
    return summary


def read_headers(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        headers = [header.strip() for header in next(csv.reader(source, strict=True), [])]
    if len(headers) < 2 or not all(headers) or len(set(headers)) != len(headers):
        raise ValueError("The CSV needs a target and at least one feature, with unique, nonempty headers.")
    return headers


class Desktop:
    def __init__(self, window):
        self.window = window
        self.completed = None
        self.events = Queue()
        self.dataset = tk.StringVar(value="Digits")
        self.data = tk.StringVar()
        self.target = tk.StringVar()
        self.task = tk.StringVar()
        self.engine = tk.StringVar(value=ENGINES[0])
        self.output = tk.StringVar(value=str(ROOT / "models"))
        self.prediction = tk.StringVar()
        self.status = tk.StringVar(value="Choose a dataset and generate a model.")

        window.title("ORIGIN Model Generator")
        window.minsize(670, 550)
        window.columnconfigure(0, weight=1)
        style = ttk.Style(window)
        style.theme_use("clam")
        style.configure(".", font=("Segoe UI", 10), background="#f5f7fb", foreground="#15233b")
        style.configure("Title.TLabel", font=("Segoe UI", 27, "bold"), foreground="#132c5a")
        style.configure("Subtitle.TLabel", foreground="#495b73")
        style.configure("TEntry", padding=5)
        style.configure("TCombobox", padding=5)
        style.configure("TButton", padding=(12, 6))
        style.configure("Generate.TButton", background="#19458b", foreground="white", padding=(17, 9))
        style.map("Generate.TButton", background=[("disabled", "#64748b"), ("active", "#2159af")])

        panel = ttk.Frame(window, padding=(26, 18, 26, 22))
        panel.grid(sticky="nsew")
        panel.columnconfigure(1, weight=1)
        ttk.Label(panel, text="ORIGIN", style="Title.TLabel").grid(row=0, columnspan=3, sticky="w")
        ttk.Label(panel, text="Generate a portable neural network from a labeled CSV.", style="Subtitle.TLabel").grid(
            row=1, columnspan=3, sticky="w", pady=(0, 17),
        )

        presets = self.combo(panel, 2, "Dataset", self.dataset, (*PRESETS, "Custom CSV"))
        presets.bind("<<ComboboxSelected>>", self.change_dataset)
        self.data_field, self.data_button = self.path_field(panel, 3, "Training CSV", self.data, self.choose_training)
        self.data_field.bind("<FocusOut>", self.refresh_targets)
        self.target_field = self.combo(panel, 4, "Target column", self.target, ())
        self.combo(panel, 5, "Task", self.task, TASKS)
        self.combo(panel, 6, "Engine", self.engine, ENGINES)
        self.path_field(panel, 7, "Save models in", self.output, self.choose_output)
        self.path_field(panel, 8, "Prediction CSV (optional)", self.prediction, self.choose_prediction)

        actions = ttk.Frame(panel)
        actions.grid(row=9, columnspan=3, sticky="w", pady=(15, 9))
        self.generate_button = ttk.Button(actions, text="Generate", style="Generate.TButton", command=self.start)
        self.generate_button.pack(side="left", padx=(0, 10))
        self.open_button = ttk.Button(actions, text="Open model folder", command=self.open_folder, state="disabled")
        self.open_button.pack(side="left")
        status = ttk.Label(panel, textvariable=self.status, wraplength=605, style="Subtitle.TLabel")
        status.grid(row=10, columnspan=3, sticky="ew")
        panel.bind("<Configure>", lambda event: status.configure(wraplength=max(300, event.width - 52)))
        self.change_dataset()
        window.after(100, self.poll)

    def combo(self, panel, row, label, variable, values):
        ttk.Label(panel, text=label).grid(row=row, column=0, sticky="w", padx=(0, 14), pady=5)
        field = ttk.Combobox(panel, textvariable=variable, values=values, state="readonly")
        field.grid(row=row, column=1, sticky="ew", pady=4)
        return field

    def path_field(self, panel, row, label, variable, command):
        ttk.Label(panel, text=label).grid(row=row, column=0, sticky="w", padx=(0, 14), pady=5)
        field = ttk.Entry(panel, textvariable=variable)
        field.grid(row=row, column=1, sticky="ew", pady=4)
        button = ttk.Button(panel, text="Browse…", command=command)
        button.grid(row=row, column=2, padx=(9, 0), pady=4)
        return field, button

    def change_dataset(self, _event=None):
        preset = PRESETS.get(self.dataset.get())
        if preset is None:
            self.data.set("")
            self.target.set("")
            self.prediction.set("")
            self.target_field.configure(values=())
            self.data_field.configure(state="normal")
            self.data_button.configure(state="normal")
            return
        data, target, task, prediction = preset
        self.data.set(str(ROOT / data))
        self.target.set(target)
        self.task.set(task.capitalize())
        self.prediction.set(str(ROOT / prediction))
        self.data_field.configure(state="readonly")
        self.data_button.configure(state="disabled")
        self.refresh_targets()

    def refresh_targets(self, _event=None):
        data = self.data.get().strip()
        if not data:
            return
        try:
            headers = read_headers(Path(data).expanduser())
        except (OSError, UnicodeError, csv.Error, ValueError) as error:
            self.target_field.configure(values=())
            self.target.set("")
            self.status.set(str(error))
            return
        self.target_field.configure(values=headers)
        if self.target.get() not in headers:
            self.target.set("target" if "target" in headers else headers[-1])

    def choose_training(self):
        path = filedialog.askopenfilename(parent=self.window, title="Choose training CSV", filetypes=CSV_FILES)
        if path:
            self.data.set(path)
            self.refresh_targets()

    def choose_prediction(self):
        path = filedialog.askopenfilename(parent=self.window, title="Choose prediction CSV", filetypes=CSV_FILES)
        if path:
            self.prediction.set(path)

    def choose_output(self):
        path = filedialog.askdirectory(parent=self.window, title="Choose where to save models")
        if path:
            self.output.set(path)

    def start(self):
        try:
            paths = (self.data.get().strip(), self.output.get().strip())
            if not all(paths):
                raise ValueError("Choose a training CSV and a folder for your models.")
            data, parent = (Path(path).expanduser().resolve() for path in paths)
            target = self.target.get()
            if target not in read_headers(data):
                raise ValueError("Choose a target column from the training CSV.")
            prediction_text = self.prediction.get().strip()
            prediction = Path(prediction_text).expanduser().resolve() if prediction_text else None
            if prediction is not None and not prediction.is_file():
                raise ValueError("Choose an existing prediction CSV or clear the optional field.")
            name = re.sub(r"[^a-zA-Z0-9_-]+", "-", data.stem).strip("-_")[:32] or "model"
            destination = parent / f"{name}-{datetime.now():%Y%m%d-%H%M%S-%f}"
        except (OSError, UnicodeError, csv.Error, ValueError) as error:
            self.status.set(str(error))
            return

        self.completed = None
        self.generate_button.configure(state="disabled")
        self.open_button.configure(state="disabled")
        self.status.set("Generating model…")
        task, engine = self.task.get().lower(), self.engine.get().lower()
        Thread(target=self.run, args=(data, target, task, engine, destination, prediction), daemon=True).start()

    def run(self, data, target, task, engine, destination, prediction):
        try:
            summary = generate(
                data, target, task, engine, destination, prediction,
                lambda message: self.events.put(("progress", message, None)),
            )
            self.events.put(("complete", summary, destination))
        except (OSError, RuntimeError) as error:
            saved = destination if (destination / "model.py").is_file() else None
            self.events.put(("error", str(error), saved))

    def poll(self):
        try:
            while True:
                kind, message, folder = self.events.get_nowait()
                if kind == "progress":
                    self.status.set(message)
                    continue
                self.completed = folder
                self.generate_button.configure(state="normal")
                self.open_button.configure(state="normal" if folder else "disabled")
                if kind == "complete":
                    files = "model.py, model.json, weights.npz"
                    if (folder / "predictions.csv").is_file():
                        files += ", predictions.csv"
                    self.status.set(f"Saved {files}\n{folder}")
                else:
                    self.status.set(f"Model saved. Prediction failed.\n{message}" if folder else message)
        except Empty:
            self.window.after(100, self.poll)

    def open_folder(self):
        try:
            if sys.platform == "win32":
                os.startfile(self.completed)
            else:
                subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(self.completed)])
        except OSError as error:
            self.status.set(str(error))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", type=Path, metavar="MODEL_DIR", help="run the bundled resistor example without opening a window")
    parser.add_argument("--engine", choices=("origin", "opus"), default="origin", help="engine for the smoke run")
    arguments = parser.parse_args()
    if arguments.smoke is not None:
        data, target, task, prediction = PRESETS["Resistor"]
        try:
            result = generate(ROOT / data, target, task, arguments.engine, arguments.smoke.resolve(), ROOT / prediction)
        except (OSError, RuntimeError) as error:
            parser.exit(1, f"{error}\n")
        print(result)
        print(f"Wrote {arguments.smoke.resolve() / 'predictions.csv'}.")
        return
    window = tk.Tk()
    Desktop(window)
    window.mainloop()


if __name__ == "__main__":
    main()

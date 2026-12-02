import csv
import math
import queue
import runpy
import subprocess
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import yaml
from PIL import Image, ImageDraw, ImageFilter, ImageOps, ImageTk


def _run_frozen_worker():
    worker_index = sys.argv.index("--diffpir-worker")
    worker_path = Path(sys.argv[worker_index + 1]).resolve()
    sys.argv = [str(worker_path), *sys.argv[worker_index + 2:]]
    sys.path.insert(0, str(worker_path.parent))
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    runpy.run_path(str(worker_path), run_name="__main__")


if "--diffpir-worker" in sys.argv:
    _run_frozen_worker()
    raise SystemExit(0)

from engine import CONFIGS, REPO, ROOT, RUNS, history, prepare_image, run


TASK_NAMES = {
    "deblur": "Défloutage",
    "sr": "Super-résolution",
    "inpaint": "Inpainting",
}
TASK_IDS = {label: task_id for task_id, label in TASK_NAMES.items()}
MODELS = ("diffusion_ffhq_10m", "256x256_diffusion_uncond")


def _make_demo_image():
    image = Image.new("RGB", (256, 256))
    draw = ImageDraw.Draw(image)
    for y in range(256):
        blend = y / 255
        color = (
            round(16 + blend * 24),
            round(38 + blend * 68),
            round(75 + blend * 86),
        )
        draw.line((0, y, 255, y), fill=color)
    draw.ellipse((76, 35, 180, 139), fill="#f3b4cf")
    draw.polygon(((0, 174), (54, 100), (108, 174)), fill="#203849")
    draw.polygon(((59, 175), (154, 91), (244, 175)), fill="#142d40")
    draw.polygon(((0, 190), (62, 165), (118, 188), (190, 160), (256, 190), (256, 256), (0, 256)), fill="#124b60")
    for y in range(202, 252, 11):
        draw.line((12, y, 245, y), fill="#4a8d9c", width=2)
    return image


def _render_demo_preview(image, lambda_value, zeta, steps):
    source = ImageOps.fit(image.convert("RGB"), (256, 256))
    observation = source.filter(ImageFilter.GaussianBlur(1.0 + zeta * 4.0))
    if zeta:
        noise = Image.effect_noise(source.size, 65).convert("RGB")
        observation = Image.blend(observation, noise, min(0.18, zeta * 0.18))

    prior_weight = min(0.95, 0.15 + lambda_value / 50 + steps / 500)
    restored = Image.blend(observation, source, prior_weight)
    return observation, restored


class DiffPIRDesktopApp:
    def __init__(self, root):
        self.root = root
        self.root.title("DiffPIR Interactive Lab")
        self.root.geometry("1180x800")
        self.root.minsize(960, 680)
        self.events = queue.Queue()
        self.running = False
        self.image_path = None
        self.reference_image = None
        self.preview_refs = {}
        self.image_sources = {}
        self.last_run_name = None
        self.series_variable = None
        self.demo_image = None
        self.demo_preview_refs = {}
        self.demo_display_images = {}
        self.process_image = None
        self.process_photo = None

        self.task_var = tk.StringVar(value=TASK_NAMES["deblur"])
        self.lambda_var = tk.StringVar(value="7.0")
        self.zeta_var = tk.StringVar(value="0.3")
        self.steps_var = tk.StringVar(value="100")
        self.noise_var = tk.StringVar(value="12.75")
        self.seed_var = tk.StringVar(value="42")
        self.model_var = tk.StringVar(value=MODELS[0])
        self.lpips_var = tk.BooleanVar(value=True)
        self.mask_type_var = tk.StringVar(value="random")
        self.mask_prob_var = tk.StringVar(value="0.5")
        self.optimize_var = tk.BooleanVar(value=False)
        self.optimize_param_var = tk.StringVar(value="lambda_")
        self.optimize_values_var = tk.StringVar(value="3,7,12")
        self.demo_lambda_var = tk.DoubleVar(value=2.0)
        self.demo_zeta_var = tk.DoubleVar(value=0.1)
        self.demo_steps_var = tk.IntVar(value=100)

        self._build_ui()
        self._load_task_config()
        self._load_demo_image()
        self._refresh_history()
        self.root.protocol("WM_DELETE_WINDOW", self._close)
        self.root.after(100, self._poll_events)

    def _build_ui(self):
        style = ttk.Style(self.root)
        if "vista" in style.theme_names():
            style.theme_use("vista")
        style.configure("Title.TLabel", font=("Segoe UI", 18, "bold"))
        style.configure("Subtitle.TLabel", font=("Segoe UI", 10))
        style.configure("Status.TLabel", font=("Segoe UI", 10, "bold"), foreground="#17324D")
        style.configure("TNotebook.Tab", padding=(12, 7), font=("Segoe UI", 10))
        style.configure("Primary.TButton", font=("Segoe UI", 10, "bold"))

        header = tk.Frame(self.root, background="#17324D", padx=20, pady=14)
        header.pack(fill="x")
        tk.Label(
            header,
            text="DIFFPIR / LAB",
            font=("Segoe UI", 18, "bold"),
            foreground="#FFFFFF",
            background="#17324D",
        ).pack(anchor="w")
        tk.Label(
            header,
            text="Laboratoire interactif de restauration d’images · NTIRE 2023",
            font=("Segoe UI", 10),
            foreground="#D6E4F0",
            background="#17324D",
        ).pack(anchor="w", pady=(3, 0))

        self.tabs = ttk.Notebook(self.root)
        self.tabs.pack(fill="both", expand=True, padx=14, pady=(0, 14))
        self.experiment_tab = ttk.Frame(self.tabs, padding=12)
        self.history_tab = ttk.Frame(self.tabs, padding=12)
        self.course_tab = ttk.Frame(self.tabs, padding=18)
        self.demo_tab = ttk.Frame(self.tabs, padding=12)
        self.tabs.add(self.demo_tab, text="Démo interactive")
        self.tabs.add(self.experiment_tab, text="Expérience")
        self.tabs.add(self.history_tab, text="Historique")
        self.tabs.add(self.course_tab, text="À propos")
        self._build_experiment_tab()
        self._build_demo_tab()
        self._build_history_tab()
        self._build_course_tab()

    def _build_experiment_tab(self):
        self.experiment_tab.columnconfigure(0, weight=0)
        self.experiment_tab.columnconfigure(1, weight=1)
        self.experiment_tab.rowconfigure(0, weight=1)
        controls = ttk.LabelFrame(self.experiment_tab, text="Paramètres principaux", padding=12)
        controls.grid(row=0, column=0, sticky="ns", padx=(0, 12))
        controls.columnconfigure(1, weight=1)

        row = 0
        ttk.Label(controls, text="Tâche").grid(row=row, column=0, sticky="w", pady=4)
        task_box = ttk.Combobox(
            controls,
            textvariable=self.task_var,
            values=list(TASK_NAMES.values()),
            state="readonly",
            width=24,
        )
        task_box.grid(row=row, column=1, sticky="ew", pady=4)
        task_box.bind("<<ComboboxSelected>>", self._on_task_changed)
        row += 1

        ttk.Label(controls, text="Image de référence").grid(row=row, column=0, sticky="w", pady=4)
        image_frame = ttk.Frame(controls)
        image_frame.grid(row=row, column=1, sticky="ew", pady=4)
        self.image_name = ttk.Label(image_frame, text="Aucune image", width=19)
        self.image_name.pack(side="left", fill="x", expand=True)
        ttk.Button(image_frame, text="Choisir…", command=self._choose_image).pack(side="right")
        ttk.Button(image_frame, text="Exemple", command=self._load_demo_image).pack(
            side="right", padx=(0, 4)
        )
        row += 1

        fields = [
            ("λ — régularisation", self.lambda_var, "0.1 à 25"),
            ("ζ — bruit neuf", self.zeta_var, "0 à 1"),
            ("Étapes (iter_num)", self.steps_var, "10 à 200"),
            ("Bruit σ (0–255)", self.noise_var, "0 à 51"),
            ("Seed", self.seed_var, "0 à 999999"),
        ]
        for label, variable, _hint in fields:
            ttk.Label(controls, text=label).grid(row=row, column=0, sticky="w", pady=4)
            ttk.Entry(controls, textvariable=variable, width=12).grid(
                row=row, column=1, sticky="ew", pady=4
            )
            row += 1

        ttk.Label(controls, text="Checkpoint").grid(row=row, column=0, sticky="w", pady=4)
        ttk.Combobox(
            controls,
            textvariable=self.model_var,
            values=MODELS,
            state="readonly",
            width=25,
        ).grid(row=row, column=1, sticky="ew", pady=4)
        row += 1

        ttk.Checkbutton(
            controls,
            text="Calculer LPIPS (ajoute du temps)",
            variable=self.lpips_var,
        ).grid(row=row, column=0, columnspan=2, sticky="w", pady=(5, 8))
        row += 1

        ttk.Label(controls, text="Type de masque").grid(row=row, column=0, sticky="w", pady=4)
        ttk.Combobox(
            controls,
            textvariable=self.mask_type_var,
            values=("random", "box"),
            state="readonly",
            width=12,
        ).grid(row=row, column=1, sticky="ew", pady=4)
        row += 1
        ttk.Label(controls, text="Probabilité masque").grid(row=row, column=0, sticky="w", pady=4)
        ttk.Entry(controls, textvariable=self.mask_prob_var, width=12).grid(
            row=row, column=1, sticky="ew", pady=4
        )
        row += 1

        ttk.Separator(controls).grid(row=row, column=0, columnspan=2, sticky="ew", pady=9)
        row += 1
        ttk.Checkbutton(
            controls,
            text="Balayage d’un paramètre (max. 8 essais)",
            variable=self.optimize_var,
            command=self._toggle_optimization,
        ).grid(row=row, column=0, columnspan=2, sticky="w")
        row += 1
        ttk.Label(controls, text="Paramètre").grid(row=row, column=0, sticky="w", pady=4)
        ttk.Combobox(
            controls,
            textvariable=self.optimize_param_var,
            values=("lambda_", "zeta", "iter_num"),
            state="readonly",
            width=12,
        ).grid(row=row, column=1, sticky="ew", pady=4)
        row += 1
        ttk.Label(controls, text="Valeurs séparées par virgules").grid(
            row=row, column=0, columnspan=2, sticky="w", pady=(4, 2)
        )
        row += 1
        self.optimize_values_entry = ttk.Entry(
            controls, textvariable=self.optimize_values_var, state="disabled"
        )
        self.optimize_values_entry.grid(row=row, column=0, columnspan=2, sticky="ew", pady=3)
        row += 1

        self.run_button = ttk.Button(
            controls,
            text="Lancer DiffPIR",
            style="Primary.TButton",
            command=self._start_run,
        )
        self.run_button.grid(row=row, column=0, columnspan=2, sticky="ew", pady=(12, 4))
        row += 1
        ttk.Button(
            controls,
            text="Ouvrir le dossier des résultats",
            command=self._open_runs_folder,
        ).grid(row=row, column=0, columnspan=2, sticky="ew", pady=4)

        output = ttk.Frame(self.experiment_tab)
        output.grid(row=0, column=1, sticky="nsew")
        for column in range(3):
            output.columnconfigure(column, weight=1)
        output.rowconfigure(0, weight=3, minsize=260)
        output.rowconfigure(3, weight=2, minsize=170)
        self.image_labels = {}
        for column, (key, caption) in enumerate(
            (
                ("reference", "Référence · x"),
                ("degraded", "Observation · y"),
                ("restored", "Restauration · x̂"),
            )
        ):
            panel = ttk.LabelFrame(output, text=caption, padding=8)
            panel.grid(row=0, column=column, sticky="nsew", padx=4)
            panel.rowconfigure(0, weight=1)
            panel.columnconfigure(0, weight=1)
            image_label = ttk.Label(panel, text="Importez une image", anchor="center")
            image_label.grid(row=0, column=0, sticky="nsew")
            image_label.bind(
                "<Configure>",
                lambda event, image_name=key: self._fit_result_image(image_name, event),
            )
            self.image_labels[key] = image_label

        metrics = ttk.LabelFrame(output, text="Mesures de l’expérience", padding=(10, 7))
        metrics.grid(row=1, column=0, columnspan=3, sticky="ew", pady=(10, 4))
        for column in range(4):
            metrics.columnconfigure(column, weight=1)
        self.metric_vars = {}
        for column, (key, title) in enumerate(
            (
                ("psnr", "PSNR"),
                ("lpips", "LPIPS"),
                ("seconds", "Durée"),
                ("iter_num", "Étapes demandées"),
            )
        ):
            card = ttk.Frame(metrics, padding=(8, 2))
            card.grid(row=0, column=column, sticky="ew")
            ttk.Label(card, text=title, style="Subtitle.TLabel").pack(anchor="w")
            value = tk.StringVar(value="—")
            ttk.Label(card, textvariable=value, font=("Segoe UI", 13, "bold")).pack(anchor="w")
            self.metric_vars[key] = value

        self.status_var = tk.StringVar(value="Prêt")
        ttk.Label(output, textvariable=self.status_var, style="Status.TLabel").grid(
            row=2, column=0, columnspan=3, sticky="w", pady=(4, 5)
        )

        result_tabs = ttk.Notebook(output)
        self.result_tabs = result_tabs
        result_tabs.grid(row=3, column=0, columnspan=3, sticky="nsew")
        series_frame = ttk.Frame(result_tabs, padding=4)
        log_frame = ttk.Frame(result_tabs, padding=4)
        process_frame = ttk.Frame(result_tabs, padding=8)
        self.process_frame = process_frame
        result_tabs.add(series_frame, text="Essais de cette série")
        result_tabs.add(process_frame, text="Progression DiffPIR")
        result_tabs.add(log_frame, text="Journal")
        self.process_image_label = ttk.Label(
            process_frame,
            text="Les étapes apparaîtront après une restauration réelle.",
            anchor="center",
        )
        self.process_image_label.pack(fill="both", expand=True)
        self.process_image_label.bind("<Configure>", self._fit_process_image)
        series_frame.rowconfigure(0, weight=1)
        series_frame.columnconfigure(0, weight=1)
        columns = ("trial", "variation", "psnr", "lpips", "seconds")
        self.series_tree = ttk.Treeview(series_frame, columns=columns, show="headings", height=5)
        for column, title, width in (
            ("trial", "Essai", 55),
            ("variation", "Paramètre étudié", 145),
            ("psnr", "PSNR (dB)", 90),
            ("lpips", "LPIPS", 80),
            ("seconds", "Durée (s)", 85),
        ):
            self.series_tree.heading(column, text=title)
            self.series_tree.column(column, width=width, anchor="center")
        self.series_tree.grid(row=0, column=0, sticky="nsew")
        series_scrollbar = ttk.Scrollbar(
            series_frame, orient="vertical", command=self.series_tree.yview
        )
        series_scrollbar.grid(row=0, column=1, sticky="ns")
        self.series_tree.configure(yscrollcommand=series_scrollbar.set)
        self.log_text = tk.Text(log_frame, height=6, wrap="word", state="disabled")
        self.log_text.pack(fill="both", expand=True)

    def _build_demo_tab(self):
        self.demo_tab.columnconfigure(0, weight=1)
        self.demo_tab.rowconfigure(2, weight=1, minsize=360)
        ttk.Label(
            self.demo_tab,
            text=(
                "Aperçu pédagogique en direct · modifiez λ, ζ et les étapes pour voir "
                "comment évolue une restauration illustrative."
            ),
            style="Title.TLabel",
            wraplength=1050,
        ).grid(row=0, column=0, sticky="w", pady=(0, 10))

        controls = ttk.LabelFrame(self.demo_tab, text="Paramètres d’illustration", padding=10)
        controls.grid(row=1, column=0, sticky="ew")
        for column in range(3):
            controls.columnconfigure(column, weight=1)
        for column, (label, variable, start, end) in enumerate(
            (
                ("λ — régularisation", self.demo_lambda_var, 0.1, 25.0),
                ("ζ — bruit réinjecté", self.demo_zeta_var, 0.0, 1.0),
                ("Étapes", self.demo_steps_var, 10, 200),
            )
        ):
            ttk.Label(controls, text=label).grid(row=0, column=column, sticky="w", padx=8)
            ttk.Scale(
                controls,
                from_=start,
                to=end,
                variable=variable,
                command=self._update_demo_preview,
            ).grid(row=1, column=column, sticky="ew", padx=8)
        ttk.Button(
            controls,
            text="Utiliser ces paramètres pour une vraie expérience",
            command=self._apply_demo_settings,
        ).grid(row=2, column=0, columnspan=3, sticky="e", padx=8, pady=(8, 0))

        preview = ttk.Frame(self.demo_tab)
        preview.grid(row=2, column=0, sticky="nsew", pady=(10, 0))
        preview.rowconfigure(0, weight=1)
        for column in range(3):
            preview.columnconfigure(column, weight=1)
        self.demo_image_labels = {}
        for column, (name, title) in enumerate(
            (
                ("reference", "Image de référence"),
                ("observation", "Observation simulée"),
                ("restored", "Aperçu restauré"),
            )
        ):
            panel = ttk.LabelFrame(preview, text=title, padding=6)
            panel.grid(row=0, column=column, sticky="nsew", padx=4)
            panel.rowconfigure(0, weight=1)
            panel.columnconfigure(0, weight=1)
            label = ttk.Label(panel, text="Chargement de l’image exemple…", anchor="center")
            label.grid(row=0, column=0, sticky="nsew")
            label.bind(
                "<Configure>",
                lambda event, image_name=name: self._fit_demo_image(image_name, event),
            )
            self.demo_image_labels[name] = label

        self.demo_disclaimer = ttk.Label(
            self.demo_tab,
            text=(
                "Cette prévisualisation est illustrative, pas une inférence DiffPIR ni une mesure "
                "scientifique. Lancez une expérience pour obtenir les résultats réels."
            ),
            wraplength=1050,
            justify="left",
        )
        self.demo_disclaimer.grid(row=3, column=0, sticky="w", pady=(8, 0))

    def _update_demo_preview(self, *_):
        if self.demo_image is None:
            return
        observation, restored = _render_demo_preview(
            self.demo_image,
            float(self.demo_lambda_var.get()),
            float(self.demo_zeta_var.get()),
            int(float(self.demo_steps_var.get())),
        )
        images = {
            "reference": self.demo_image,
            "observation": observation,
            "restored": restored,
        }
        self.demo_display_images = images
        for name in images:
            self._fit_demo_image(name)

    def _apply_demo_settings(self):
        self.task_var.set(TASK_NAMES["sr"])
        self._on_task_changed()
        self.lambda_var.set(f"{float(self.demo_lambda_var.get()):.1f}")
        self.zeta_var.set(f"{float(self.demo_zeta_var.get()):.2f}")
        self.steps_var.set(str(int(float(self.demo_steps_var.get()))))
        self.noise_var.set("12.75")
        self.tabs.select(self.experiment_tab)
        self.status_var.set("Paramètres de démonstration appliqués à la super-résolution")

    def _build_history_tab(self):
        self.history_tab.rowconfigure(0, weight=1)
        self.history_tab.columnconfigure(0, weight=1)
        columns = ("run", "task", "seconds", "psnr", "lpips", "lambda_", "zeta", "iter_num")
        self.history_tree = ttk.Treeview(
            self.history_tab, columns=columns, show="headings", height=18
        )
        headings = {
            "run": "Essai",
            "task": "Tâche",
            "seconds": "Secondes",
            "psnr": "PSNR",
            "lpips": "LPIPS",
            "lambda_": "λ",
            "zeta": "ζ",
            "iter_num": "Étapes",
        }
        for column in columns:
            self.history_tree.heading(column, text=headings[column])
            self.history_tree.column(column, width=115, anchor="center")
        self.history_tree.grid(row=0, column=0, sticky="nsew")
        scrollbar = ttk.Scrollbar(
            self.history_tab, orient="vertical", command=self.history_tree.yview
        )
        scrollbar.grid(row=0, column=1, sticky="ns")
        self.history_tree.configure(yscrollcommand=scrollbar.set)
        actions = ttk.Frame(self.history_tab)
        actions.grid(row=1, column=0, sticky="w", pady=(10, 0))
        ttk.Button(actions, text="Actualiser", command=self._refresh_history).pack(side="left")
        ttk.Button(actions, text="Exporter CSV", command=self._export_history).pack(
            side="left", padx=8
        )

    def _build_course_tab(self):
        content = (
            "DiffPIR Interactive Lab\n\n"
            "DiffPIR combine un modèle de diffusion pré-entraîné et une étape de fidélité "
            "aux observations pour résoudre des problèmes inverses d’image.\n\n"
            "Tâches disponibles\n"
            "• Défloutage : restauration après flou.\n"
            "• Super-résolution : reconstruction depuis une image de basse résolution.\n"
            "• Inpainting : reconstruction des zones masquées.\n\n"
            "Paramètres principaux\n"
            "• λ (lambda_) contrôle la régularisation.\n"
            "• ζ (zeta) contrôle le bruit réinjecté à chaque transition.\n"
            "• iter_num fixe le nombre d’étapes demandé.\n"
            "• Seed rend l’expérience reproductible lorsque les autres conditions sont identiques.\n\n"
            "La démo interactive est une illustration instantanée, pas une inférence. "
            "La progression réelle de DiffPIR est affichée séparément après une restauration.\n\n"
            "Les réglages avancés proviennent automatiquement du fichier YAML associé à la tâche. "
            "Les résultats réels ne sont affichés que si le processus DiffPIR se termine correctement.\n\n"
            "Présentation des résultats\n"
            "• Les trois images suivent le protocole visuel de l’article : référence, "
            "observation dégradée et restauration DiffPIR; la progression intermédiaire est "
            "disponible dans son propre onglet.\n"
            "• LPIPS est calculé par défaut avec les poids VGG; PSNR et LPIPS sont issus du "
            "journal du dépôt.\n"
            "• FID nécessite un ensemble d’images et n’est donc pas calculé pour un essai isolé.\n"
            "• Les méthodes de comparaison de l’article ne sont pas exécutées ici; leurs "
            "résultats publiés restent distincts des mesures locales.\n\n"
            "Dépôt officiel : https://github.com/yuanzhi-zhu/DiffPIR\n"
            "Article : https://arxiv.org/abs/2305.08995"
        )
        text = tk.Text(self.course_tab, wrap="word", font=("Segoe UI", 11), padx=12, pady=12)
        text.pack(fill="both", expand=True)
        text.insert("1.0", content)
        text.configure(state="disabled")

    def _task_id(self):
        return TASK_IDS[self.task_var.get()]

    def _on_task_changed(self, _event=None):
        defaults = {
            "deblur": ("7.0", "0.3", "100", "12.75"),
            "sr": ("8.0", "0.2", "100", "12.75"),
            "inpaint": ("7.0", "1.0", "20", "0.0"),
        }[self._task_id()]
        self.lambda_var.set(defaults[0])
        self.zeta_var.set(defaults[1])
        self.steps_var.set(defaults[2])
        self.noise_var.set(defaults[3])
        self._load_task_config()

    def _load_task_config(self):
        config_path = REPO / "configs" / CONFIGS[self._task_id()]
        if config_path.is_file():
            config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        else:
            config = {
                "task": self._task_id(),
                "seed": 42,
                "noise_level_img": float(self.noise_var.get()),
                "model_name": self.model_var.get(),
                "iter_num": int(self.steps_var.get()),
                "lambda_": float(self.lambda_var.get()),
                "zeta": float(self.zeta_var.get()),
                "calc_LPIPS": self.lpips_var.get(),
            }
        if not isinstance(config, dict):
            raise ValueError(f"Configuration invalide : {config_path}")
        self.task_config = config

    def _choose_image(self):
        path = filedialog.askopenfilename(
            title="Choisir une image de référence",
            filetypes=(("Images", "*.png *.jpg *.jpeg *.bmp"), ("Tous les fichiers", "*.*")),
        )
        if not path:
            return
        try:
            with Image.open(path) as image:
                prepared = prepare_image(image)
            self.image_path = Path(path)
            self.reference_image = prepared.copy()
            self.demo_image = prepared.copy()
            self.image_name.configure(text=self.image_path.name)
            self._show_image("reference", prepared)
            self._update_demo_preview()
        except (OSError, ValueError) as exc:
            messagebox.showerror("Image invalide", str(exc), parent=self.root)

    def _load_demo_image(self):
        image_paths = (
            ROOT / "assets" / "demo-default.jpg",
            REPO / "demo_assets" / "demo-default.jpg",
            REPO / "testsets" / "demo_test" / "69929.png",
        )
        try:
            image_path = next((path for path in image_paths if path.is_file()), None)
            if image_path is not None:
                with Image.open(image_path) as image:
                    prepared = prepare_image(image)
                self.image_path = image_path
                label = f"{image_path.name} · image exemple"
            else:
                prepared = _make_demo_image()
                self.image_path = None
                label = "Illustration synthétique"
            self.reference_image = prepared.copy()
            self.demo_image = prepared.copy()
            self.image_name.configure(text=label)
            self._show_image("reference", prepared)
            self._update_demo_preview()
            self.last_run_name = None
            self._clear_result_previews()
            for variable in self.metric_vars.values():
                variable.set("—")
            for item in self.series_tree.get_children():
                self.series_tree.delete(item)
            self.process_image_label.configure(
                image="", text="Lancez une restauration pour voir les étapes réelles."
            )
            self.process_image = None
            self.process_photo = None
            self.status_var.set("Nouvelle session prête · image exemple chargée")
        except (OSError, ValueError) as exc:
            messagebox.showerror("Image de démonstration indisponible", str(exc), parent=self.root)

    def _show_image(self, name, image):
        self.image_sources[name] = image.convert("RGB").copy()
        self._fit_result_image(name)

    def _fit_result_image(self, name, event=None):
        image = self.image_sources.get(name)
        if image is None:
            return
        label = self.image_labels[name]
        width = event.width if event else label.winfo_width()
        height = event.height if event else label.winfo_height()
        if width <= 8 or height <= 8:
            return
        preview = ImageOps.contain(image, (width - 8, height - 8))
        photo = ImageTk.PhotoImage(preview)
        self.preview_refs[name] = photo
        label.configure(image=photo, text="")

    def _fit_process_image(self, event=None):
        if self.process_image is None:
            return
        width = event.width if event else self.process_image_label.winfo_width()
        height = event.height if event else self.process_image_label.winfo_height()
        size = (900, 140) if width <= 16 or height <= 16 else (width - 16, height - 16)
        preview = ImageOps.contain(self.process_image, size)
        self.process_photo = ImageTk.PhotoImage(preview)
        self.process_image_label.configure(image=self.process_photo, text="")

    def _fit_demo_image(self, name, event=None):
        image = self.demo_display_images.get(name)
        label = self.demo_image_labels[name]
        width = event.width if event else label.winfo_width()
        height = event.height if event else label.winfo_height()
        if image is None or width <= 12 or height <= 12:
            return
        preview = ImageOps.contain(image, (width - 12, height - 12))
        photo = ImageTk.PhotoImage(preview)
        self.demo_preview_refs[name] = photo
        label.configure(image=photo, text="")

    def _clear_result_previews(self):
        for name in ("degraded", "restored"):
            self.image_labels[name].configure(image="", text="En attente du résultat")
            self.preview_refs.pop(name, None)
            self.image_sources.pop(name, None)

    def _read_params(self):
        try:
            config = dict(self.task_config)
            lambda_value = float(self.lambda_var.get())
            zeta_value = float(self.zeta_var.get())
            steps = int(self.steps_var.get())
            noise = float(self.noise_var.get())
            seed = int(self.seed_var.get())
            mask_prob = float(self.mask_prob_var.get())
            if not math.isfinite(lambda_value) or not 0.1 <= lambda_value <= 25:
                raise ValueError("λ doit être compris entre 0,1 et 25.")
            if not math.isfinite(zeta_value) or not 0 <= zeta_value <= 1:
                raise ValueError("ζ doit être compris entre 0 et 1.")
            if not 10 <= steps <= 200:
                raise ValueError("iter_num doit être compris entre 10 et 200.")
            if not math.isfinite(noise) or not 0 <= noise <= 51:
                raise ValueError("Le bruit nominal doit être compris entre 0 et 51.")
            if not 0 <= seed <= 999999:
                raise ValueError("La seed doit être comprise entre 0 et 999999.")
            if not math.isfinite(mask_prob) or not 0.1 <= mask_prob <= 0.9:
                raise ValueError("La probabilité de masque doit être comprise entre 0,1 et 0,9.")
            config.update(
                task=self._task_id(),
                lambda_=lambda_value,
                zeta=zeta_value,
                iter_num=steps,
                noise_level_img=noise,
                seed=seed,
                model_name=self.model_var.get(),
                calc_LPIPS=self.lpips_var.get(),
            )
            if self._task_id() == "sr":
                config["sf"] = 4
            if self._task_id() == "inpaint":
                config["mask_type"] = self.mask_type_var.get()
                config["mask_prob_range"] = [mask_prob, mask_prob]
            return config
        except (TypeError, ValueError, yaml.YAMLError) as exc:
            raise ValueError(f"Paramètres invalides : {exc}") from exc

    def _build_run_configs(self, base_config):
        if not self.optimize_var.get():
            return [base_config]
        raw_values = [value.strip() for value in self.optimize_values_var.get().split(",")]
        try:
            values = [float(value) for value in raw_values if value]
        except ValueError as exc:
            raise ValueError("Les valeurs d’optimisation doivent être numériques.") from exc
        if not 1 <= len(values) <= 8:
            raise ValueError("Indiquez entre 1 et 8 valeurs.")
        variable = self.optimize_param_var.get()
        configs = []
        for value in values:
            if not math.isfinite(value):
                raise ValueError("Les valeurs doivent être finies.")
            if variable == "lambda_" and not 0.1 <= value <= 25:
                raise ValueError("Les valeurs lambda_ doivent être comprises entre 0,1 et 25.")
            if variable == "zeta" and not 0 <= value <= 1:
                raise ValueError("Les valeurs zeta doivent être comprises entre 0 et 1.")
            if variable == "iter_num" and (
                not value.is_integer() or not 10 <= value <= 200
            ):
                raise ValueError("Les valeurs iter_num doivent être des entiers entre 10 et 200.")
            config = dict(base_config)
            config[variable] = int(value) if variable == "iter_num" else value
            configs.append(config)
        return configs

    def _start_run(self):
        if self.reference_image is None:
            messagebox.showwarning("Image requise", "Choisissez une image de référence.", parent=self.root)
            return
        try:
            image = prepare_image(self.reference_image)
            configs = self._build_run_configs(self._read_params())
        except (OSError, ValueError) as exc:
            messagebox.showerror("Impossible de lancer", str(exc), parent=self.root)
            return

        self.running = True
        self.series_variable = (
            self.optimize_param_var.get() if self.optimize_var.get() else None
        )
        self.last_run_name = None
        for item in self.series_tree.get_children():
            self.series_tree.delete(item)
        self._clear_result_previews()
        self.process_image_label.configure(
            image="", text="La progression réelle apparaîtra après le calcul."
        )
        self.process_image = None
        self.process_photo = None
        for variable in self.metric_vars.values():
            variable.set("—")
        self.run_button.configure(state="disabled")
        self.status_var.set("DiffPIR en cours…")
        self._append_log(f"Lancement de {len(configs)} essai(s).")
        self._set_close_enabled(False)
        thread = threading.Thread(
            target=self._run_worker,
            args=(image, self._task_id(), configs),
            daemon=True,
        )
        thread.start()

    def _run_worker(self, image, task, configs):
        for index, config in enumerate(configs, start=1):
            self.events.put(("log", f"Essai {index}/{len(configs)}"))
            try:
                result = run(
                    image,
                    task,
                    config,
                    lambda line, i=index, total=len(configs): self.events.put(
                        ("log", f"[{i}/{total}] {line}")
                    ),
                )
            except (
                AssertionError,
                ImportError,
                KeyError,
                OSError,
                RuntimeError,
                ValueError,
                yaml.YAMLError,
                subprocess.SubprocessError,
            ) as exc:
                self.events.put(("error", str(exc)))
                return
            self.events.put(("result", result))
        self.events.put(("done", None))

    def _poll_events(self):
        try:
            while True:
                event, payload = self.events.get_nowait()
                if event == "log":
                    self._append_log(payload)
                elif event == "result":
                    self.last_run_name = payload["run"]
                    self._display_result(payload)
                elif event == "error":
                    self.running = False
                    self.run_button.configure(state="normal")
                    self._set_close_enabled(True)
                    self.status_var.set("Échec du traitement")
                    messagebox.showerror("DiffPIR a échoué", payload, parent=self.root)
                elif event == "done":
                    self.running = False
                    self.run_button.configure(state="normal")
                    self._set_close_enabled(True)
                    self.status_var.set("Expérience(s) terminée(s)")
                    self._refresh_history()
        except queue.Empty:
            pass
        self.root.after(100, self._poll_events)

    def _display_result(self, result):
        folder = RUNS / result["run"]
        for name in ("reference", "degraded", "restored"):
            path = folder / f"{name}.png"
            if path.is_file():
                with Image.open(path) as image:
                    self._show_image(name, image.copy())
        process_path = folder / "process.png"
        if process_path.is_file():
            with Image.open(process_path) as image:
                self.process_image = image.convert("RGB").copy()
            self.process_image_label.configure(text="")
            self.result_tabs.select(self.process_frame)
            self.root.after_idle(self._fit_process_image)
        else:
            self.process_image = None
            self.process_image_label.configure(
                image="", text="Aucune étape intermédiaire n’a été enregistrée."
            )
        psnr = result.get("psnr")
        lpips = result.get("lpips")
        self.metric_vars["psnr"].set(
            f"{psnr:.2f} dB" if psnr is not None else "Non calculé"
        )
        self.metric_vars["lpips"].set(
            f"{lpips:.4f}" if lpips is not None else "Non calculé"
        )
        self.metric_vars["seconds"].set(f"{result['seconds']:.1f} s")
        self.metric_vars["iter_num"].set(str(result.get("iter_num", "—")))
        variation = "Paramètres fixes"
        if self.series_variable:
            value = result.get(self.series_variable)
            symbol = {"lambda_": "λ", "zeta": "ζ", "iter_num": "Étapes"}.get(
                self.series_variable, self.series_variable
            )
            variation = f"{symbol} = {value}"
        trial_number = len(self.series_tree.get_children()) + 1
        self.series_tree.insert(
            "",
            "end",
            values=(
                trial_number,
                variation,
                f"{psnr:.2f}" if psnr is not None else "n/d",
                f"{lpips:.4f}" if lpips is not None else "n/d",
                f"{result['seconds']:.1f}",
            ),
        )
        self.status_var.set(
            f"{TASK_NAMES.get(result.get('task'), result.get('task', 'DiffPIR'))} terminé · "
            f"Essai {trial_number} · {result['run']}"
        )

    def _append_log(self, line):
        self.log_text.configure(state="normal")
        self.log_text.insert("end", line + "\n")
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def _toggle_optimization(self):
        self.optimize_values_entry.configure(
            state="normal" if self.optimize_var.get() else "disabled"
        )

    def _refresh_history(self):
        for item in self.history_tree.get_children():
            self.history_tree.delete(item)
        try:
            rows = history()
        except (OSError, ValueError, yaml.YAMLError) as exc:
            self._append_log(f"Impossible de lire l’historique : {exc}")
            return
        for row in rows:
            self.history_tree.insert(
                "",
                "end",
                values=(
                    row.get("run", ""),
                    TASK_NAMES.get(row.get("task"), row.get("task", "")),
                    f"{row.get('seconds', 0):.1f}",
                    row.get("psnr") if row.get("psnr") is not None else "",
                    row.get("lpips") if row.get("lpips") is not None else "",
                    row.get("lambda_", ""),
                    row.get("zeta", ""),
                    row.get("iter_num", ""),
                ),
            )

    def _export_history(self):
        rows = history()
        if not rows:
            messagebox.showinfo("Historique vide", "Aucun essai à exporter.", parent=self.root)
            return
        path = filedialog.asksaveasfilename(
            title="Exporter l’historique",
            defaultextension=".csv",
            filetypes=(("Fichier CSV", "*.csv"),),
        )
        if not path:
            return
        columns = sorted({key for row in rows for key in row})
        try:
            with open(path, "w", newline="", encoding="utf-8-sig") as file:
                writer = csv.DictWriter(file, fieldnames=columns)
                writer.writeheader()
                writer.writerows(rows)
        except OSError as exc:
            messagebox.showerror("Échec de l’export", str(exc), parent=self.root)
            return
        messagebox.showinfo("Export terminé", f"Fichier enregistré :\n{path}", parent=self.root)

    def _open_runs_folder(self):
        RUNS.mkdir(parents=True, exist_ok=True)
        if sys.platform == "win32":
            import os
            try:
                os.startfile(str(RUNS))
            except OSError as exc:
                messagebox.showerror("Dossier inaccessible", str(exc), parent=self.root)
        else:
            messagebox.showinfo("Dossier des résultats", str(RUNS), parent=self.root)

    def _set_close_enabled(self, enabled):
        self.root.protocol("WM_DELETE_WINDOW", self._close if enabled else self._wait_before_close)

    def _wait_before_close(self):
        messagebox.showinfo(
            "Traitement en cours",
            "Attendez la fin de DiffPIR avant de fermer l’application.",
            parent=self.root,
        )

    def _close(self):
        self.root.destroy()


def main():
    root = tk.Tk()
    DiffPIRDesktopApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()

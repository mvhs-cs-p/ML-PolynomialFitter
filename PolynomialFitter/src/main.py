import tkinter as tk
from tkinter import ttk

import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg


class PolynomialFitterUI:

    DATA_SET_SQUARE = 0
    DATA_SET_SQUARE_ROOT = 1
    DATA_SET_LOG = 2
    DATA_SET_MAX = 3

    rng = np.random.default_rng(42)
    data_point_count = 60

    # Squared data
    x_squared = np.linspace(0, 4, data_point_count)
    y_squared = x_squared**2 + rng.normal(loc=0, scale=1.0, size=x_squared.shape)

    # Square-root data
    x_square_root = np.linspace(0, 64, data_point_count)
    y_square_root = np.sqrt(x_square_root) + rng.normal(loc=0, scale=1.0, size=x_square_root.shape)

    # Log data
    x_log = np.linspace(1, 60, data_point_count)
    y_log = np.log(x_log) + rng.normal(loc=0, scale=0.3, size=x_log.shape)


    data_sets = {"Square": (x_squared, y_squared, (0, 4), (-1, 10)),
                 "Square_Root": (x_square_root, y_square_root, (0, 64), (0, 10)),
                 "Log": (x_log, y_log, (1, 60),(-0.3, 8))}

    def __init__(self, root):
        self.root = root
        self.root.title("Polynomial Fitter")

        # data
        self.current_data_Set = PolynomialFitterUI.DATA_SET_SQUARE
        self.X = None
        self.y = None
        self.x_axis_limits = (None, None)
        self.y_axis_limits = (None, None)

        # model parameters
        self.w = 1.0
        self.w1 = 1.0
        self.b = 0.0
        self.step = 0.1  # parameter change step size

        # layout
        main = ttk.Frame(root, padding=10)
        main.pack(fill="both", expand=True)
        plot_frame = ttk.Frame(main)
        plot_frame.pack(side="left", fill="both", expand=True)
        controls = ttk.Frame(main)
        controls.pack(side="right", fill="y", padx=(10, 0))

        # matplotlib figure embedded in tk
        self.fig = Figure(figsize=(8, 6), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self.ax.set_xlabel("X")
        self.ax.set_ylabel("y")
        self.ax.set_xlim(0, 9)
        self.ax.set_ylim(0, 15)
        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_frame)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

        # control widgets
        ttk.Label(controls, text="Model").pack(anchor="w")
        ttk.Button(controls, text="Next", command=lambda: self.next_dataset()).pack(fill="x")
        ttk.Button(controls, text="Previous", command=lambda: self.previous_dataset()).pack(fill="x", pady=(0, 10))
        ttk.Label(controls, text="Step size").pack(anchor="w")
        self.step_var = tk.DoubleVar(value=self.step)
        step_entry = ttk.Entry(controls, textvariable=self.step_var, width=10)
        step_entry.pack(anchor="w", pady=(0, 10))

        self.w_label = ttk.Label(controls, text="")
        self.w1_label = ttk.Label(controls, text="")
        self.b_label = ttk.Label(controls, text="")
        self.w_label.pack(anchor="w")
        self.w1_label.pack(anchor="w")
        self.b_label.pack(anchor="w", pady=(0, 10))

        ttk.Label(controls, text="Adjust w").pack(anchor="w")
        ttk.Button(controls, text="w +", command=lambda: self.change_param("w", +1)).pack(fill="x")
        ttk.Button(controls, text="w -", command=lambda: self.change_param("w", -1)).pack(fill="x", pady=(0, 10))

        ttk.Label(controls, text="Adjust w1").pack(anchor="w")
        ttk.Button(controls, text="w1 +", command=lambda: self.change_param("w1", +1)).pack(fill="x")
        ttk.Button(controls, text="w1 -", command=lambda: self.change_param("w1", -1)).pack(fill="x", pady=(0, 10))

        ttk.Label(controls, text="Adjust b").pack(anchor="w")
        ttk.Button(controls, text="b +", command=lambda: self.change_param("b", +1)).pack(fill="x")
        ttk.Button(controls, text="b -", command=lambda: self.change_param("b", -1)).pack(fill="x", pady=(0, 10))

        ttk.Button(controls, text="Reset", command=self.reset).pack(fill="x")

        # initial draw
        self.change_dataset(self.current_data_Set)
        self.reset_model()
        self.update_labels()
        self.redraw()


    def predict(self, x_points):
        if self.current_data_Set == PolynomialFitterUI.DATA_SET_SQUARE:
            return self.w * x_points + self.w1 * (x_points ** 2) + self.b
        elif self.current_data_Set == PolynomialFitterUI.DATA_SET_SQUARE_ROOT:
            return self.w * x_points + self.w1 * (x_points ** (1/2)) + self.b
        elif self.current_data_Set == PolynomialFitterUI.DATA_SET_LOG:
            return self.w * x_points  + self.w1 * (np.log(x_points))  + self.b
        return None

    def update_labels(self):
        self.w_label.config(text=f"w = {self.w:.3f}")
        self.w1_label.config(text=f"w1 = {self.w1:.3f}")
        self.b_label.config(text=f"b = {self.b:.3f}")

    def change_param(self, param, direction):
        # read step size safely
        try:
            self.step = float(self.step_var.get())
        except Exception:
            self.step = 0.1
            self.step_var.set(self.step)

        delta = direction * self.step
        if param == "w":
            self.w += delta
        elif param == "w1":
            self.w1 += delta
        else:
            self.b += delta

        self.update_labels()
        self.redraw()

    def next_dataset(self):
        self.current_data_Set = (self.current_data_Set + 1) % PolynomialFitterUI.DATA_SET_MAX
        print("Current Data Set is", self.current_data_Set)
        self.change_dataset(self.current_data_Set)
        self.reset_model()
        self.update_labels()
        self.redraw()

    def previous_dataset(self):
        self.current_data_Set = (self.current_data_Set - 1) % PolynomialFitterUI.DATA_SET_MAX + PolynomialFitterUI.DATA_SET_MAX % PolynomialFitterUI.DATA_SET_MAX
        print("Current Data Set is", self.current_data_Set)
        self.change_dataset(self.current_data_Set)
        self.reset_model()
        self.update_labels()
        self.redraw()

    def change_dataset(self, dataset_str):
        if dataset_str== PolynomialFitterUI.DATA_SET_SQUARE:
            self.X = PolynomialFitterUI.data_sets["Square"][0]
            self.y = PolynomialFitterUI.data_sets["Square"][1]
            self.x_axis_limits = PolynomialFitterUI.data_sets["Square"][2]
            self.y_axis_limits = PolynomialFitterUI.data_sets["Square"][3]
        elif dataset_str == PolynomialFitterUI.DATA_SET_LOG:
            self.X = PolynomialFitterUI.data_sets["Log"][0]
            self.y = PolynomialFitterUI.data_sets["Log"][1]
            self.x_axis_limits = PolynomialFitterUI.data_sets["Log"][2]
            self.y_axis_limits = PolynomialFitterUI.data_sets["Log"][3]
        elif dataset_str == PolynomialFitterUI.DATA_SET_SQUARE_ROOT:
            self.X = PolynomialFitterUI.data_sets["Square_Root"][0]
            self.y = PolynomialFitterUI.data_sets["Square_Root"][1]
            self.x_axis_limits = PolynomialFitterUI.data_sets["Square_Root"][2]
            self.y_axis_limits = PolynomialFitterUI.data_sets["Square_Root"][3]

    def reset_model(self):
        self.w = 0
        self.w1 = 0
        self.b = np.mean(self.y)

    # def change_model(self, next):
    #     if next:
    #         self.current_data_Set = (self.current_data_Set + 1) % PolynomialFitterUI.DATA_SET_MAX
    #         print("Current Data Set is", self.current_data_Set)
    #     else:
    #         self.current_data_Set = (self.current_data_Set - 1) % PolynomialFitterUI.DATA_SET_MAX + PolynomialFitterUI.DATA_SET_MAX % PolynomialFitterUI.DATA_SET_MAX
    #         print("Current Data Set is", self.current_data_Set)
    #
    #     if self.current_data_Set == PolynomialFitterUI.DATA_SET_SQUARE:
    #         self.X = PolynomialFitterUI.data_sets["Square"][0]
    #         self.y = PolynomialFitterUI.data_sets["Square"][1]
    #         self.x_axis_limits = PolynomialFitterUI.data_sets["Square"][2]
    #         self.y_axis_limits = PolynomialFitterUI.data_sets["Square"][3]
    #     elif self.current_data_Set == PolynomialFitterUI.DATA_SET_LOG:
    #         self.X = PolynomialFitterUI.data_sets["Log"][0]
    #         self.y = PolynomialFitterUI.data_sets["Log"][1]
    #         self.x_axis_limits = PolynomialFitterUI.data_sets["Log"][2]
    #         self.y_axis_limits = PolynomialFitterUI.data_sets["Log"][3]
    #     elif self.current_data_Set == PolynomialFitterUI.DATA_SET_SQUARE_ROOT:
    #         self.X = PolynomialFitterUI.data_sets["Square_Root"][0]
    #         self.y = PolynomialFitterUI.data_sets["Square_Root"][1]
    #         self.x_axis_limits = PolynomialFitterUI.data_sets["Square_Root"][2]
    #         self.y_axis_limits = PolynomialFitterUI.data_sets["Square_Root"][3]
    #     self.update_labels()
    #     self.redraw()


    def get_string_parameters(self):
        return f"{self.w:.4f}", f"{self.w1:.4f}", f"{self.b:.4f}"

    def reset(self):
        self.w = 1.0
        self.b = 0.0
        self.step = 0.1
        self.step_var.set(self.step)
        self.update_labels()
        self.redraw()

    def redraw(self):

        self.ax.cla()
        string_params = self.get_string_parameters()
        if self.current_data_Set == PolynomialFitterUI.DATA_SET_SQUARE:
            self.ax.set_title(f"ŷ = {string_params[0]}x + {string_params[1]}x² + {string_params[2]}")
        elif self.current_data_Set == PolynomialFitterUI.DATA_SET_LOG:
            self.ax.set_title(f"ŷ = {string_params[0]}x + {string_params[1]}log(x) + {string_params[2]}")
        elif self.current_data_Set == PolynomialFitterUI.DATA_SET_SQUARE_ROOT:
            self.ax.set_title(f"ŷ = {string_params[0]}x + {string_params[1]}√x + {string_params[2]}")
        self.ax.set_xlabel("X")
        self.ax.set_ylabel("y")
        self.ax.set_xlim(self.x_axis_limits)
        self.ax.set_ylim(self.y_axis_limits)

        # draw data
        self.ax.scatter(self.X, self.y)

        # draw model
        x_min, x_max = float(np.min(self.X)), float(np.max(self.X))
        x_line = np.linspace(x_min, x_max, 200)
        y_line = self.predict(x_line)
        self.ax.plot(x_line, y_line, color="red", lw=2)


        self.ax.margins(x=0.05, y=0.1)
        self.canvas.draw_idle()


if __name__ == "__main__":
    root = tk.Tk()
    app = PolynomialFitterUI(root)
    root.mainloop()

# -*- coding: utf-8 -*-
"""
Simulador de sistemas LTI continuos y discretos
Universidad del Cauca - FIET

Restricción: NO se usan scipy.signal, control, numpy.convolve ni numpy.fft.
Solo numpy básico (arange, zeros, exp, sin, cos, abs, angle) y matplotlib.
Ejecutar:  python simulador_lti.py
"""
import tkinter as tk
from tkinter import ttk, messagebox

import numpy as np
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.patches import Circle, Wedge

# ----------------------------------------------------------------------
# PARÁMETROS GLOBALES
# ----------------------------------------------------------------------
DT = 0.005          # paso de integración para la convolución continua
T_INICIO = -1.0     # instante inicial mostrado en señales continuas
INF = np.inf

# Valores por defecto del Sistema C (tomados del PDF: h[n]=(1/2)^n u[n]-(1/4)^n u[-n-1])
A_DEF, B_DEF = 0.5, 0.25


# ======================================================================
# 1. NÚCLEO MATEMÁTICO (implementado desde cero)
# ======================================================================
def convolucion_continua(x, h, dt):
    """
    Aproximación de la integral de convolución por suma de Riemann:
        y[k] = dt * sum_m x[m] * h[k-m]
    Cada muestra x[m] aporta x[m]*h desplazado m posiciones (el bucle interno
    se hace con una operación vectorizada elemental para que sea rápido).
    Devuelve un vector de longitud len(x)+len(h)-1.
    """
    Nx, Nh = len(x), len(h)
    y = np.zeros(Nx + Nh - 1)
    for m in range(Nx):
        if x[m] != 0.0:
            y[m:m + Nh] += x[m] * h      # aporte de x[m] a y[m], y[m+1], ...
    return dt * y


def convolucion_discreta(x, n_x, h, n_h):
    """
    Suma de convolución y[n] = sum_k x[k] h[n-k] con manejo de índices.
    La muestra x[n_x[i]] * h[n_h[j]] contribuye al instante n = n_x[i] + n_h[j].
    El primer instante de y es n_x[0] + n_h[0] (puede ser negativo).
    """
    Nx, Nh = len(x), len(h)
    y = np.zeros(Nx + Nh - 1)
    for i in range(Nx):
        for j in range(Nh):
            y[i + j] += x[i] * h[j]
    n_y0 = int(n_x[0] + n_h[0])
    n_y = np.arange(n_y0, n_y0 + Nx + Nh - 1)
    return n_y, y


def evaluar_polinomio(coef, z):
    """Regla de Horner. coef en potencias descendentes: [a_N, ..., a_0]."""
    z = np.asarray(z, dtype=complex)
    r = np.zeros_like(z)
    for c in coef:
        r = r * z + c
    return r


def respuesta_frecuencia(num, den, dominio, w):
    """
    TC: H(jw) = N(s)/D(s) evaluada en s = jw
    TD: H(e^{jW}) = N(z)/D(z) evaluada en z = e^{jW}
    """
    p = 1j * w if dominio == "TC" else np.exp(1j * w)
    return evaluar_polinomio(num, p) / evaluar_polinomio(den, p)


# ======================================================================
# 2. DEFINICIÓN DE SEÑALES Y SISTEMAS
# ======================================================================
def texto_roc(dom, lo, hi):
    """Expresión matemática de la ROC (lo, hi = límites; vacía si lo >= hi)."""
    if lo >= hi:
        return "∅ (vacía: no existe ningún valor de " + ("s" if dom == "TC" else "z") + " donde converja)"
    if dom == "TC":
        return f"Re{{s}} > {lo:g}"
    if lo <= 0 and np.isfinite(hi):
        return f"|z| < {hi:g}"
    if lo > 0 and not np.isfinite(hi):
        return f"|z| > {lo:g}"
    return f"{lo:g} < |z| < {hi:g}"


def construir_sistema(clave, T=10.0, a=A_DEF, b=B_DEF, N=20):
    """Devuelve un diccionario con h, H, polos, ceros y ROC analíticos."""
    if clave == "A":
        t = DT * np.arange(int(round(T / DT)))
        h = np.exp(-2 * t) * (np.sin(5 * t) + np.cos(5 * t))
        d = dict(dom="TC", nombre="Sistema A (continuo)",
                 Htxt="H(s) = (s+7)/(s²+4s+29)",
                 num=[1, 7], den=[1, 4, 29],
                 ceros=[-7 + 0j], polos=[-2 + 5j, -2 - 5j],
                 roc_lo=-2.0, roc_hi=INF, t=t, h=h, nota="")
    elif clave == "B":
        t = DT * np.arange(int(round(T / DT)))
        h = np.exp(-3 * t) + np.exp(-5 * t)
        d = dict(dom="TC", nombre="Sistema B (continuo)",
                 Htxt="H(s) = 2(s+4)/((s+3)(s+5))",
                 num=[2, 8], den=[1, 8, 15],
                 ceros=[-4 + 0j], polos=[-3 + 0j, -5 + 0j],
                 roc_lo=-3.0, roc_hi=INF, t=t, h=h, nota="")
    elif clave == "C":
        n_h = np.arange(-N, N + 1)
        h = np.zeros(len(n_h))
        for i, n in enumerate(n_h):                 # h[n] = a^n u[n] - b^n u[-n-1]
            h[i] = (a ** int(n)) if n >= 0 else -(b ** int(n))
        roc_lo, roc_hi = abs(a), abs(b)
        nota = f"h[n] truncada en n∈[{-N},{N}]. "
        if roc_lo >= roc_hi:
            nota += ("La transformada Z bilateral NO converge para ningún z "
                     f"(|z|>{roc_lo:g} y |z|<{roc_hi:g} no se intersectan): "
                     "H(z) es solo una expresión formal. La parte anticausal crece "
                     "como (1/b)^|n|, por eso la salida truncada es enorme.")
        d = dict(dom="TD", nombre="Sistema C (discreto, bilateral)",
                 Htxt=(f"H(z) = 1/(1−{a:g}z⁻¹) + 1/(1−{b:g}z⁻¹) = "
                       f"z(2z−{a + b:g})/((z−{a:g})(z−{b:g}))"),
                 num=[2, -(a + b), 0], den=[1, -(a + b), a * b],
                 ceros=[0j, (a + b) / 2 + 0j], polos=[a + 0j, b + 0j],
                 roc_lo=roc_lo, roc_hi=roc_hi, n_h=n_h, h=h, nota=nota)
    elif clave == "D":
        N = 25
        n_h = np.arange(-N, 1)                      # n = -25 ... 0
        h = np.zeros(len(n_h))
        # y[n-1]+y[n-2]+y[n-3]=x[n]  ->  h[n] = delta[n+3] - h[n+1] - h[n+2]
        # (se resuelve hacia atrás, de n=0 hacia n=-N; h[n]=0 para n>0)
        for n in range(0, -N - 1, -1):
            delta = 1.0 if n == -3 else 0.0
            h1 = h[n + 1 + N] if n + 1 <= 0 else 0.0
            h2 = h[n + 2 + N] if n + 2 <= 0 else 0.0
            h[n + N] = delta - h1 - h2
        r3 = np.sqrt(3.0)
        d = dict(dom="TD", nombre="Sistema D (discreto, anticausal)",
                 Htxt="H(z) = z³/(z²+z+1)",
                 num=[1, 0, 0, 0], den=[1, 1, 1],
                 ceros=[0j, 0j, 0j],
                 polos=[complex(-0.5, r3 / 2), complex(-0.5, -r3 / 2)],
                 roc_lo=0.0, roc_hi=1.0, n_h=n_h, h=h,
                 nota=("h[n] = 1,−1,0,1,−1,0,... desde n=−3 hacia la izquierda "
                       "(periódica, no decae). Se trunca en n∈[−25,0]; los extremos "
                       "de la salida son efecto de la truncación."))
    else:
        raise ValueError("Sistema desconocido.")
    d["roc_txt"] = texto_roc(d["dom"], d["roc_lo"], d["roc_hi"])
    return d


def analizar_estabilidad(sis):
    """
    existe: la ROC no es vacía.
    estable: la ROC contiene el eje jw (TC, Re{s}=0) o el círculo |z|=1 (TD).
    La respuesta en frecuencia existe si y solo si la ROC contiene esa frontera.
    """
    ref = 0.0 if sis["dom"] == "TC" else 1.0
    existe = sis["roc_lo"] < sis["roc_hi"]
    estable = existe and (sis["roc_lo"] < ref < sis["roc_hi"])
    return existe, estable


def fmt_c(z):
    if abs(z.imag) < 1e-12:
        return f"{z.real:.4g}"
    return f"{z.real:.4g}{'+' if z.imag >= 0 else '-'}j{abs(z.imag):.4g}"


def texto_analisis(sis, existe, estable):
    tc = sis["dom"] == "TC"
    ref = "el eje jω (Re{s}=0)" if tc else "el círculo unitario |z|=1"
    L = [sis["nombre"], sis["Htxt"],
         "Polos: " + ", ".join(fmt_c(p) for p in sis["polos"]),
         "Ceros: " + ", ".join(fmt_c(z) for z in sis["ceros"]),
         "ROC: " + sis["roc_txt"]]
    if not existe:
        L.append("Estabilidad: INESTABLE. La ROC es vacía, h no es absolutamente "
                 "sumable/integrable y no hay respuesta en frecuencia.")
    elif estable:
        L.append(f"Estabilidad: ESTABLE (BIBO). La ROC contiene {ref}.")
    else:
        L.append(f"Estabilidad: INESTABLE. La ROC NO contiene {ref}.")
    if sis["nota"]:
        L.append("Nota: " + sis["nota"])
    return "\n".join(L)


# ======================================================================
# 3. FUNCIONES DE GRAFICACIÓN
# ======================================================================
def _anotar_multiplicidad(ax, pts, color):
    cont = {}
    for p in pts:
        k = (round(p.real, 6), round(p.imag, 6))
        cont[k] = cont.get(k, 0) + 1
    for (re, im), c in cont.items():
        if c > 1:
            ax.annotate(f"×{c}", (re, im), textcoords="offset points",
                        xytext=(7, 7), color=color, fontsize=10, fontweight="bold")


def graficar_polos_ceros(ax, sis, existe, estable):
    dom, lo, hi = sis["dom"], sis["roc_lo"], sis["roc_hi"]
    polos = np.array(sis["polos"], dtype=complex)
    ceros = np.array(sis["ceros"], dtype=complex)
    todos = np.concatenate([polos, ceros])

    if dom == "TC":
        M = 1.5 * max(1.0, np.max(np.abs(todos.real)), np.max(np.abs(todos.imag)))
        ax.set_xlim(-M, M)
        ax.set_ylim(-M, M)
        if existe:
            ax.axvspan(max(lo, -M), min(hi, M), color="tab:green", alpha=0.25,
                       label="ROC")
        ax.axvline(0, color="k", ls="--", lw=1, label="eje jω")
        ax.set_xlabel(r"Re{s}  ($\sigma$)")
        ax.set_ylabel(r"Im{s}  ($j\omega$)")
        ax.set_title("Polos, ceros y ROC (plano s)")
    else:
        R = 1.3 * max(1.0, np.max(np.abs(todos)))
        if np.isfinite(hi):
            R = max(R, 1.3 * hi)
        ax.set_xlim(-R, R)
        ax.set_ylim(-R, R)
        if existe:
            if lo <= 0:                                   # interior del círculo
                p = Circle((0, 0), hi, color="tab:green", alpha=0.25, label="ROC")
            elif not np.isfinite(hi):                     # exterior
                p = Wedge((0, 0), 3 * R, 0, 360, width=3 * R - lo,
                          color="tab:green", alpha=0.25, label="ROC")
            else:                                         # anillo
                p = Wedge((0, 0), hi, 0, 360, width=hi - lo,
                          color="tab:green", alpha=0.25, label="ROC")
            ax.add_patch(p)
        ax.add_patch(Circle((0, 0), 1, fill=False, ls="--", color="k", lw=1.2,
                            label="|z|=1"))
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("Re{z}")
        ax.set_ylabel("Im{z}")
        ax.set_title("Polos, ceros y ROC (plano z)")

    ax.plot(ceros.real, ceros.imag, "o", mfc="none", mec="blue", ms=9, mew=2,
            label="Ceros")
    ax.plot(polos.real, polos.imag, "x", color="red", ms=10, mew=2, label="Polos")
    _anotar_multiplicidad(ax, ceros, "blue")
    _anotar_multiplicidad(ax, polos, "red")
    ax.axhline(0, color="gray", lw=0.6)
    ax.axvline(0, color="gray", lw=0.6)
    ax.grid(True, alpha=0.4)

    veredicto = "ESTABLE (BIBO)" if estable else "INESTABLE"
    ax.text(0.02, 0.02, f"ROC: {sis['roc_txt']}\n{veredicto}",
            transform=ax.transAxes, fontsize=8, va="bottom",
            bbox=dict(boxstyle="round", fc="white", alpha=0.9,
                      ec="green" if estable else "red"))
    ax.legend(loc="upper left", fontsize=7)


def graficar_respuesta_frecuencia(ax, sis, existe_Hf):
    tc = sis["dom"] == "TC"
    if not existe_Hf:
        ax.set_xticks([])
        ax.set_yticks([])
        ref = "eje jω" if tc else "círculo unitario"
        ax.text(0.5, 0.5,
                f"La Respuesta en Frecuencia\nNO existe porque la ROC\nno incluye el {ref}",
                ha="center", va="center", fontsize=13, fontweight="bold",
                color="red", transform=ax.transAxes)
        ax.set_title("Respuesta en frecuencia")
        return
    if tc:
        w = np.linspace(-40, 40, 2000)
        xl = r"$\omega$ [rad/s]"
        lm, lf = r"$|H(j\omega)|$", r"$\angle H(j\omega)$"
    else:
        w = np.linspace(-np.pi, np.pi, 2000)
        xl = r"$\Omega$ [rad/muestra]"
        lm, lf = r"$|H(e^{j\Omega})|$", r"$\angle H(e^{j\Omega})$"
    H = respuesta_frecuencia(sis["num"], sis["den"], sis["dom"], w)
    l1, = ax.plot(w, np.abs(H), color="tab:blue", label="Magnitud " + lm)
    ax.set_xlabel(xl)
    ax.set_ylabel("Magnitud", color="tab:blue")
    ax.grid(True, alpha=0.4)
    ax2 = ax.twinx()
    l2, = ax2.plot(w, np.angle(H), color="tab:orange", ls="--", label="Fase " + lf)
    ax2.set_ylabel("Fase [rad]", color="tab:orange")
    if not tc:
        ax.set_xticks([-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi])
        ax.set_xticklabels(["−π", "−π/2", "0", "π/2", "π"])
    ax.legend(handles=[l1, l2], loc="upper right", fontsize=7)
    ax.set_title("Respuesta en frecuencia")


def graficar_senal(ax, eje, v, discreta, titulo, xl, yl, color):
    if discreta:
        ax.stem(eje, v)
        ax.set_xticks(np.arange(int(eje[0]), int(eje[-1]) + 1,
                                max(1, (len(eje)) // 15)))
    else:
        ax.plot(eje, v, color=color, label=titulo)
        ax.legend(loc="upper right", fontsize=7)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_title(titulo)
    ax.set_xlabel(xl)
    ax.set_ylabel(yl)
    ax.grid(True, alpha=0.4)


# ======================================================================
# 4. INTERFAZ GRÁFICA (Tkinter)
# ======================================================================
SENALES = {
    "A": ("TC", "Señal A: x(t) = A·e^(−λt)·u(t)"),
    "B": ("TC", "Señal B: x(t) = cos(2πf₀t)·u(t)"),
    "C": ("TD", "Señal C: x[n] = [1, 1, 0̃, 1, 1]"),
    "D": ("TD", "Señal D: x[n] = [1, 0, 1̃, 0, 1]"),
}
SISTEMAS = {
    "A": ("TC", "Sistema A (continuo): h(t)=e^(−2t)[sin5t+cos5t]u(t)"),
    "B": ("TC", "Sistema B (continuo): h(t)=[e^(−3t)+e^(−5t)]u(t)"),
    "C": ("TD", "Sistema C (discreto): h[n]=aⁿu[n]−bⁿu[−n−1]"),
    "D": ("TD", "Sistema D (discreto): y[n−1]+y[n−2]+y[n−3]=x[n] (anticausal)"),
}


class App:
    def __init__(self, root):
        self.root = root
        root.title("Simulador de sistemas LTI continuos y discretos - Unicauca")
        root.geometry("1300x800")
        root.protocol("WM_DELETE_WINDOW", self._cerrar)

        izq = ttk.Frame(root, padding=6)
        izq.pack(side="left", fill="y")
        der = ttk.Frame(root)
        der.pack(side="right", fill="both", expand=True)

        self.entries, self.vars = {}, {}

        # --- Señal -----------------------------------------------------
        f1 = ttk.LabelFrame(izq, text="1. Señal de entrada", padding=6)
        f1.pack(fill="x", pady=4)
        self.cb_sen = ttk.Combobox(f1, state="readonly", width=44,
                                   values=[v[1] for v in SENALES.values()])
        self.cb_sen.set(SENALES["A"][1])
        self.cb_sen.grid(row=0, column=0, columnspan=2, pady=2)
        self.cb_sen.bind("<<ComboboxSelected>>", self._al_cambiar_senal)
        self._fila(f1, 1, "A (amplitud):", "A", "1.0")
        self._fila(f1, 2, "λ (decaimiento ≥ 0):", "lam", "1.0")
        self._fila(f1, 3, "f₀ [Hz] (0 < f₀ ≤ 50):", "f0", "1.0")
        self._fila(f1, 4, "Duración T [s] (1 a 60):", "T", "10")

        # --- Sistema ---------------------------------------------------
        f2 = ttk.LabelFrame(izq, text="2. Sistema LTI (solo compatibles)", padding=6)
        f2.pack(fill="x", pady=4)
        self.cb_sis = ttk.Combobox(f2, state="readonly", width=44)
        self.cb_sis.grid(row=0, column=0, columnspan=2, pady=2)
        self.cb_sis.bind("<<ComboboxSelected>>", self._al_cambiar_sistema)
        self._fila(f2, 1, "a (Sistema C):", "a", str(A_DEF))
        self._fila(f2, 2, "b (Sistema C, b≠0):", "b", str(B_DEF))
        self._fila(f2, 3, "N truncación (1 a 40):", "N", "20")

        ttk.Button(izq, text="▶  Simular / Actualizar",
                   command=self.simular).pack(fill="x", pady=8)

        f3 = ttk.LabelFrame(izq, text="Análisis: H, polos, ceros, ROC, estabilidad",
                            padding=4)
        f3.pack(fill="both", expand=True)
        self.txt = tk.Text(f3, width=48, height=18, wrap="word", state="disabled",
                           font=("Consolas", 9))
        self.txt.pack(fill="both", expand=True)

        # --- Figura 2x2 ------------------------------------------------
        self.fig = Figure(figsize=(9, 7), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.fig, master=der)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

        root.bind("<Return>", lambda e: self.simular())
        self._al_cambiar_senal()          # inicializa sistemas compatibles y simula

    # ---------- utilidades de GUI -------------------------------------
    def _cerrar(self):
        self.root.quit()
        self.root.destroy()

    def _fila(self, frame, fila, etiqueta, clave, defecto):
        ttk.Label(frame, text=etiqueta).grid(row=fila, column=0, sticky="w")
        v = tk.StringVar(value=defecto)
        e = ttk.Entry(frame, textvariable=v, width=14)
        e.grid(row=fila, column=1, pady=1)
        self.vars[clave], self.entries[clave] = v, e

    def _clave_senal(self):
        for k, (_, txt) in SENALES.items():
            if txt == self.cb_sen.get():
                return k

    def _clave_sistema(self):
        for k, (_, txt) in SISTEMAS.items():
            if txt == self.cb_sis.get():
                return k
        return None

    def _activar(self, clave, activo):
        self.entries[clave].config(state="normal" if activo else "disabled")

    def _actualizar_estados(self):
        ks, ksys = self._clave_senal(), self._clave_sistema()
        self._activar("A", ks == "A")
        self._activar("lam", ks == "A")
        self._activar("f0", ks == "B")
        self._activar("T", SENALES[ks][0] == "TC")
        for c in ("a", "b", "N"):
            self._activar(c, ksys == "C")

    def _al_cambiar_senal(self, _e=None):
        """Regla de compatibilidad: TC -> sistemas continuos; TD -> discretos."""
        tipo = SENALES[self._clave_senal()][0]
        compat = [k for k, (t, _) in SISTEMAS.items() if t == tipo]
        self.cb_sis["values"] = [SISTEMAS[k][1] for k in compat]
        if self._clave_sistema() not in compat:
            self.cb_sis.set(SISTEMAS[compat[0]][1])
        self._actualizar_estados()
        self.simular()

    def _al_cambiar_sistema(self, _e=None):
        self._actualizar_estados()
        self.simular()

    # ---------- lectura y validación ----------------------------------
    def _leer(self, clave, nombre, minimo=None, maximo=None, entero=False,
              no_cero=False, estricto_min=False):
        txt = self.vars[clave].get().strip().replace(",", ".")
        if txt == "":
            raise ValueError(f"El campo '{nombre}' está vacío.")
        try:
            v = float(txt)
        except ValueError:
            raise ValueError(f"'{nombre}' debe ser un número (se escribió '{txt}').")
        if not np.isfinite(v):
            raise ValueError(f"'{nombre}' debe ser un número finito.")
        if entero and v != int(v):
            raise ValueError(f"'{nombre}' debe ser un número entero (no decimal).")
        if no_cero and v == 0:
            raise ValueError(f"'{nombre}' no puede ser cero.")
        if minimo is not None and (v < minimo or (estricto_min and v == minimo)):
            op = ">" if estricto_min else "≥"
            raise ValueError(f"'{nombre}' debe ser {op} {minimo:g}.")
        if maximo is not None and v > maximo:
            raise ValueError(f"'{nombre}' debe ser ≤ {maximo:g}.")
        return int(v) if entero else v

    # ---------- simulación --------------------------------------------
    def simular(self):
        try:
            self._simular()
        except ValueError as e:
            messagebox.showwarning("Entrada inválida", str(e))
        except Exception as e:                       # nunca cerrar la app
            messagebox.showerror("Error inesperado",
                                 f"Ocurrió un error durante la simulación:\n{e}")

    def _simular(self):
        ks, ksys = self._clave_senal(), self._clave_sistema()
        if ksys is None or SENALES[ks][0] != SISTEMAS[ksys][0]:
            raise ValueError("El sistema seleccionado no es compatible con la señal.")
        tc = SENALES[ks][0] == "TC"

        # ---- señal de entrada ----
        if tc:
            T = self._leer("T", "Duración T", 1, 60)
            t = T_INICIO + DT * np.arange(int(round((T - T_INICIO) / DT)))
            mask = t >= 0                              # u(t)
            x = np.zeros(len(t))
            if ks == "A":
                A = self._leer("A", "A")
                lam = self._leer("lam", "λ", 0)
                x[mask] = A * np.exp(-lam * t[mask])
            else:
                f0 = self._leer("f0", "f₀", 0, 50, estricto_min=True)
                x[mask] = np.cos(2 * np.pi * f0 * t[mask])
            sis = construir_sistema(ksys, T=T)
        else:
            T = None
            n_x = np.arange(-2, 3)
            x = np.array([1., 1., 0., 1., 1.]) if ks == "C" else np.array([1., 0., 1., 0., 1.])
            if ksys == "C":
                a = self._leer("a", "a", -10, 10)
                b = self._leer("b", "b", -10, 10, no_cero=True)
                N = self._leer("N", "N de truncación", 1, 40, entero=True)
                sis = construir_sistema("C", a=a, b=b, N=N)
            else:
                sis = construir_sistema("D")

        # ---- convolución desde cero ----
        if tc:
            y = convolucion_continua(x, sis["h"], DT)[:len(x)]   # recorta a [t0, T)
            eje_x = eje_y = t
        else:
            eje_y, y = convolucion_discreta(x, n_x, sis["h"], sis["n_h"])
            eje_x = n_x

        existe, estable = analizar_estabilidad(sis)
        existe_Hf = existe and estable      # H(jw)/H(e^jW) existe <=> ROC contiene la frontera

        # ---- gráficas 2x2 ----
        self.fig.clf()
        axs = self.fig.subplots(2, 2)
        graficar_polos_ceros(axs[0, 0], sis, existe, estable)
        graficar_respuesta_frecuencia(axs[0, 1], sis, existe_Hf)
        if tc:
            graficar_senal(axs[1, 0], eje_x, x, False, "Señal de entrada x(t)",
                           "t [s]", "x(t)", "tab:blue")
            graficar_senal(axs[1, 1], eje_y, y, False, "Señal de salida y(t) = x*h",
                           "t [s]", "y(t)", "tab:red")
        else:
            graficar_senal(axs[1, 0], eje_x, x, True, "Señal de entrada x[n]",
                           "n", "x[n]", None)
            graficar_senal(axs[1, 1], eje_y, y, True, "Señal de salida y[n] = x*h",
                           "n", "y[n]", None)
        self.fig.tight_layout()
        self.canvas.draw()

        # ---- panel de texto ----
        self.txt.config(state="normal")
        self.txt.delete("1.0", "end")
        self.txt.insert("end", texto_analisis(sis, existe, estable))
        self.txt.config(state="disabled")


if __name__ == "__main__":
    raiz = tk.Tk()
    App(raiz)
    raiz.mainloop()
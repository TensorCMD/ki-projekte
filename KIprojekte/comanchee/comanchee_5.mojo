from std.math import sqrt, sin, cos, exp, log
from std.random import randn_float64, random_float64, seed

# ---------------------------------------------------------------
# Einstellungen
# ---------------------------------------------------------------
comptime SIDE = 28         # Bildkantenlänge. Muss ein Vielfaches von 4 sein (wegen SIMD)
comptime IMG = SIDE * SIDE # Pixel pro Bild
comptime TEMB = 16         # Größe des Zeit-Embeddings (Vielfaches von 8)
comptime IN = IMG + TEMB   # Eingabe des Netzes
comptime HID = 512         # versteckte Neuronen (Vielfaches von 8)
comptime T_STEPS = 200     # Diffusions-Zeitschritte
comptime BATCH = 16
comptime TOTAL_STEPS = 10000
comptime LOG_EVERY = 100
comptime CKPT_EVERY = 1000 # TOTAL_STEPS sollte ein Vielfaches davon sein
comptime THICK = 3        # Dicke der Muster in Pixeln (1 = dünn wie bisher)

# SIMD: Wir rechnen immer 8 Float32-Zahlen gleichzeitig
comptime SW = 8
comptime Vec = SIMD[DType.float32, SW]


# ---------------------------------------------------------------
# 1) Noise-Schedule
# ---------------------------------------------------------------
struct NoiseSchedule:
    var T: Int
    var betas: List[Float32]
    var alpha_bar: List[Float32]

    def __init__(
        out self,
        T: Int,
        beta_start: Float32 = 1e-4,
        beta_end: Float32 = 0.1,
    ):
        self.T = T
        self.betas = List[Float32]()
        self.alpha_bar = List[Float32]()
        var running = Float32(1.0)
        for t in range(T):
            var frac = Float32(t) / Float32(T - 1)
            var beta = beta_start + (beta_end - beta_start) * frac
            self.betas.append(beta)
            running = running * (1.0 - beta)
            self.alpha_bar.append(running)


def randn_vec(n: Int) -> List[Float32]:
    var v = List[Float32]()
    for _ in range(n):
        v.append(Float32(randn_float64()))
    return v^


def add_noise(
    x0: List[Float32],
    t: Int,
    schedule: NoiseSchedule,
    mut noisy: List[Float32],
    eps: List[Float32],
):
    var ab = schedule.alpha_bar[t]
    var a = sqrt(ab)
    var b = sqrt(1.0 - ab)
    for i in range(len(x0)):
        noisy[i] = a * x0[i] + b * eps[i]


# ---------------------------------------------------------------
# 2) Trainingsdaten: einfache Muster (Linien, Diagonale, Quadrat)
#    Werte: -1 = Hintergrund, +1 = Muster
# ---------------------------------------------------------------
def make_image() -> List[Float32]:
    var img = List[Float32](length=IMG, fill=-1.0)
    var kind = Int(random_float64() * 4.0)
    var pos = Int(random_float64() * Float64(SIDE - THICK + 1))
    var pos_sq = Int(random_float64() * Float64(SIDE - 2 * THICK + 1))
    if kind == 0:  # waagerechter Balken
        for d in range(THICK):
            for x in range(SIDE):
                img[(pos + d) * SIDE + x] = 1.0
    elif kind == 1:  # senkrechter Balken
        for d in range(THICK):
            for y in range(SIDE):
                img[y * SIDE + (pos + d)] = 1.0
    elif kind == 2:  # Diagonale
        for k in range(SIDE):
            for d in range(THICK):
                var c = k + d - THICK // 2
                if c >= 0 and c < SIDE:
                    img[k * SIDE + c] = 1.0
    else:  # Quadrat (Kantenlänge 2 * THICK)
        for dy in range(2 * THICK):
            for dx in range(2 * THICK):
                img[(pos_sq + dy) * SIDE + (pos_sq + dx)] = 1.0
    return img^


# ---------------------------------------------------------------
# 3) Parameter
#    Param  = normale Zahlenliste (für die Biases)
#    ParamV = Zahlen in SIMD-Vektoren zu je 8 (für die großen Gewichte)
#    Beide: Gewichte + Gradient + Adam-Zustand m, v
# ---------------------------------------------------------------
struct Param:
    var w: List[Float32]
    var g: List[Float32]
    var m: List[Float32]
    var v: List[Float32]

    def __init__(out self, n: Int, scale: Float32):
        self.w = List[Float32](length=n, fill=0.0)
        self.g = List[Float32](length=n, fill=0.0)
        self.m = List[Float32](length=n, fill=0.0)
        self.v = List[Float32](length=n, fill=0.0)
        self.randomize(scale)

    def randomize(mut self, scale: Float32):
        for i in range(len(self.w)):
            self.w[i] = Float32(randn_float64()) * scale
            self.g[i] = 0.0
            self.m[i] = 0.0
            self.v[i] = 0.0


struct ParamV:
    var w: List[Vec]
    var g: List[Vec]
    var m: List[Vec]
    var v: List[Vec]

    # n = Anzahl der Zahlen (muss durch 8 teilbar sein)
    def __init__(out self, n: Int, scale: Float32):
        var nv = n // SW
        self.w = List[Vec](length=nv, fill=Vec(0.0))
        self.g = List[Vec](length=nv, fill=Vec(0.0))
        self.m = List[Vec](length=nv, fill=Vec(0.0))
        self.v = List[Vec](length=nv, fill=Vec(0.0))
        self.randomize(scale)

    def randomize(mut self, scale: Float32):
        for i in range(len(self.w)):
            var r = Vec(0.0)
            for j in range(SW):
                r[j] = Float32(randn_float64()) * scale
            self.w[i] = r
            self.g[i] = Vec(0.0)
            self.m[i] = Vec(0.0)
            self.v[i] = Vec(0.0)


def adam_step(
    mut p: Param, lr: Float32, bc1: Float32, bc2: Float32, inv_batch: Float32
):
    for i in range(len(p.w)):
        var g = p.g[i] * inv_batch
        p.m[i] = 0.9 * p.m[i] + 0.1 * g
        p.v[i] = 0.999 * p.v[i] + 0.001 * g * g
        var mh = p.m[i] / bc1
        var vh = p.v[i] / bc2
        p.w[i] -= lr * mh / (sqrt(vh) + 1e-8)
        p.g[i] = 0.0


def adam_step_v(
    mut p: ParamV, lr: Float32, bc1: Float32, bc2: Float32, inv_batch: Float32
):
    var vlr = Vec(lr)
    var vbc1 = Vec(bc1)
    var vbc2 = Vec(bc2)
    var vinv = Vec(inv_batch)
    var eps = Vec(1e-8)
    for i in range(len(p.w)):
        var g = p.g[i] * vinv
        p.m[i] = Vec(0.9) * p.m[i] + Vec(0.1) * g
        p.v[i] = Vec(0.999) * p.v[i] + Vec(0.001) * g * g
        var mh = p.m[i] / vbc1
        var vh = p.v[i] / vbc2
        p.w[i] -= vlr * mh / (sqrt(vh) + eps)
        p.g[i] = Vec(0.0)


# ---------------------------------------------------------------
# 4) Linear-Layer mit Forward und Backward (von Hand, mit SIMD)
#    Eingabe und Ausgabe sind normale Listen. Intern werden die
#    Eingaben in 8er-Vektoren gepackt, damit die Rechnung mit
#    8 Zahlen gleichzeitig läuft. n_in muss durch 8 teilbar sein.
#    Die Gewichte liegen in derselben Reihenfolge wie vorher
#    (Zeile o, Spalte i), daher bleibt das Checkpoint-Format gleich.
# ---------------------------------------------------------------
struct Linear:
    var n_in: Int
    var n_out: Int
    var nv: Int            # Anzahl der Vektoren pro Zeile = n_in / 8
    var W: ParamV
    var b: Param
    var xv: List[Vec]      # gemerkte Eingabe (als Vektoren) für Backward

    def __init__(out self, n_in: Int, n_out: Int):
        self.n_in = n_in
        self.n_out = n_out
        self.nv = n_in // SW
        self.W = ParamV(n_in * n_out, sqrt(Float32(2.0) / Float32(n_in)))
        self.b = Param(n_out, 0.0)
        self.xv = List[Vec](length=n_in // SW, fill=Vec(0.0))

    def reset(mut self):
        self.W.randomize(sqrt(Float32(2.0) / Float32(self.n_in)))
        self.b.randomize(0.0)

    def forward(mut self, x: List[Float32]) -> List[Float32]:
        for k in range(self.nv):
            var r = Vec(0.0)
            for j in range(SW):
                r[j] = x[k * SW + j]
            self.xv[k] = r
        var y = List[Float32](length=self.n_out, fill=0.0)
        for o in range(self.n_out):
            var acc = Vec(0.0)
            var base = o * self.nv
            for k in range(self.nv):
                acc += self.W.w[base + k] * self.xv[k]
            y[o] = acc.reduce_add() + self.b.w[o]
        return y^

    def backward(mut self, dy: List[Float32]) -> List[Float32]:
        var dxv = List[Vec](length=self.nv, fill=Vec(0.0))
        for o in range(self.n_out):
            if dy[o] == 0.0:
                continue  # tote Neuronen liefern keinen Gradienten
            self.b.g[o] += dy[o]
            var d = Vec(dy[o])
            var base = o * self.nv
            for k in range(self.nv):
                self.W.g[base + k] += d * self.xv[k]
                dxv[k] += self.W.w[base + k] * d
        var dx = List[Float32](length=self.n_in, fill=0.0)
        for k in range(self.nv):
            for j in range(SW):
                dx[k * SW + j] = dxv[k][j]
        return dx^


def time_embedding(t: Int, mut inp: List[Float32]):
    var half = TEMB // 2
    for k in range(half):
        var freq = exp(-6.9078 * Float32(k) / Float32(half))
        var ang = Float32(t) * freq
        inp[IMG + 2 * k] = sin(ang)
        inp[IMG + 2 * k + 1] = cos(ang)


# ---------------------------------------------------------------
# 5) Modell: verrauschtes Bild + Zeit-Embedding -> 2 versteckte Schichten -> sauberes Bild x0
# ---------------------------------------------------------------
struct Model:
    var l1: Linear
    var l2: Linear
    var l3: Linear
    var a1: List[Float32]
    var a2: List[Float32]

    def __init__(out self):
        self.l1 = Linear(IN, HID)
        self.l2 = Linear(HID, HID)
        self.l3 = Linear(HID, IMG)
        self.a1 = List[Float32](length=HID, fill=0.0)
        self.a2 = List[Float32](length=HID, fill=0.0)
        self.l3.W.randomize(0.01)

    def reset(mut self):
        self.l1.reset()
        self.l2.reset()
        self.l3.reset()
        self.l3.W.randomize(0.01)

    def forward(mut self, x_t: List[Float32], t: Int) -> List[Float32]:
        var inp = List[Float32](length=IN, fill=0.0)
        for i in range(IMG):
            inp[i] = x_t[i]
        time_embedding(t, inp)
        var h1 = self.l1.forward(inp)
        for i in range(HID):
            if h1[i] < 0.0:
                h1[i] = 0.0
            self.a1[i] = h1[i]
        var h2 = self.l2.forward(h1)
        for i in range(HID):
            if h2[i] < 0.0:
                h2[i] = 0.0
            self.a2[i] = h2[i]
        return self.l3.forward(h2)

    def backward(mut self, dout: List[Float32]):
        var d2 = self.l3.backward(dout)
        for i in range(HID):
            if self.a2[i] <= 0.0:
                d2[i] = 0.0
        var d1 = self.l2.backward(d2)
        for i in range(HID):
            if self.a1[i] <= 0.0:
                d1[i] = 0.0
        _ = self.l1.backward(d1)


def apply_adam(mut model: Model, lr: Float32, step: Int, inv_batch: Float32):
    var bc1 = 1.0 - exp(Float32(step) * log(Float32(0.9)))
    var bc2 = 1.0 - exp(Float32(step) * log(Float32(0.999)))
    adam_step_v(model.l1.W, lr, bc1, bc2, inv_batch)
    adam_step(model.l1.b, lr, bc1, bc2, inv_batch)
    adam_step_v(model.l2.W, lr, bc1, bc2, inv_batch)
    adam_step(model.l2.b, lr, bc1, bc2, inv_batch)
    adam_step_v(model.l3.W, lr, bc1, bc2, inv_batch)
    adam_step(model.l3.b, lr, bc1, bc2, inv_batch)


# ---------------------------------------------------------------
# 6) Checkpoints (Textdatei, zwei abwechselnde Dateien)
#
#    Format: Zeile 1 = Schritt, danach pro Parameter 3 Zeilen
#    (Gewichte, Adam m, Adam v), letzte Zeile = "END".
#    Wir schreiben abwechselnd ckpt28b_0.txt und ckpt28b_1.txt. Bricht
#    das Schreiben mitten drin ab, fehlt "END" -> die Datei gilt als
#    ungültig und die andere (ältere) wird geladen.
#    Die Zahlen stehen in der gleichen Reihenfolge wie in der
#    Version ohne SIMD, alte Checkpoints gleicher Größe passen also.
# ---------------------------------------------------------------
def write_file(path: String, text: String) raises:
    with open(path, "w") as f:
        f.write(text)


def read_file(path: String) raises -> String:
    with open(path, "r") as f:
        return f.read()


def read_lines(path: String) raises -> List[String]:
    var text = read_file(path)
    var lines = List[String]()
    for s in text.split("\n"):
        var line = String(s)
        if line.byte_length() > 0:
            lines.append(line^)
    return lines^


def tensor_line(v: List[Float32]) -> String:
    var s = String()
    for i in range(len(v)):
        s += String(v[i])
        s += " "
    s += "\n"
    return s^


def tensor_line_v(v: List[Vec]) -> String:
    var s = String()
    for i in range(len(v)):
        for j in range(SW):
            s += String(v[i][j])
            s += " "
    s += "\n"
    return s^


def param_text(p: Param) -> String:
    var s = tensor_line(p.w)
    s += tensor_line(p.m)
    s += tensor_line(p.v)
    return s^


def param_text_v(p: ParamV) -> String:
    var s = tensor_line_v(p.w)
    s += tensor_line_v(p.m)
    s += tensor_line_v(p.v)
    return s^


def save_checkpoint(model: Model, step: Int, path: String) raises:
    var s = String(step)
    s += "\n"
    s += param_text_v(model.l1.W)
    s += param_text(model.l1.b)
    s += param_text_v(model.l2.W)
    s += param_text(model.l2.b)
    s += param_text_v(model.l3.W)
    s += param_text(model.l3.b)
    s += "END\n"
    write_file(path, s)


def parse_line(line: String, mut out: List[Float32]) raises -> Bool:
    var toks = line.split()
    if len(toks) != len(out):
        return False
    for i in range(len(out)):
        out[i] = Float32(atof(String(toks[i])))
    return True


def parse_line_v(line: String, mut out: List[Vec]) raises -> Bool:
    var toks = line.split()
    if len(toks) != len(out) * SW:
        return False
    for i in range(len(out)):
        var r = Vec(0.0)
        for j in range(SW):
            r[j] = Float32(atof(String(toks[i * SW + j])))
        out[i] = r
    return True


def load_param(mut p: Param, lines: List[String], mut idx: Int) raises -> Bool:
    if not parse_line(lines[idx], p.w):
        return False
    if not parse_line(lines[idx + 1], p.m):
        return False
    if not parse_line(lines[idx + 2], p.v):
        return False
    idx += 3
    return True


def load_param_v(mut p: ParamV, lines: List[String], mut idx: Int) raises -> Bool:
    if not parse_line_v(lines[idx], p.w):
        return False
    if not parse_line_v(lines[idx + 1], p.m):
        return False
    if not parse_line_v(lines[idx + 2], p.v):
        return False
    idx += 3
    return True


# Gibt den gespeicherten Schritt zurück, oder -1 wenn die Datei fehlt/ungültig ist
def peek_step(path: String) -> Int:
    try:
        var lines = read_lines(path)
        if len(lines) != 20 or lines[19] != "END":
            return -1
        return Int(atol(lines[0]))
    except:
        return -1


def load_checkpoint(path: String, mut model: Model) -> Int:
    try:
        var lines = read_lines(path)
        if len(lines) != 20 or lines[19] != "END":
            return -1
        var step = Int(atol(lines[0]))
        var idx = 1
        if not load_param_v(model.l1.W, lines, idx):
            return -1
        if not load_param(model.l1.b, lines, idx):
            return -1
        if not load_param_v(model.l2.W, lines, idx):
            return -1
        if not load_param(model.l2.b, lines, idx):
            return -1
        if not load_param_v(model.l3.W, lines, idx):
            return -1
        if not load_param(model.l3.b, lines, idx):
            return -1
        return step
    except:
        return -1


# Lädt den neuesten gültigen Checkpoint. Gibt den Schritt zurück (0 = frisch).
def load_best(mut model: Model) -> Int:
    var paths = List[String]()
    paths.append("ckpt28b_0.txt")
    paths.append("ckpt28b_1.txt")
    var s0 = peek_step(paths[0])
    var s1 = peek_step(paths[1])
    var first = 0 if s0 >= s1 else 1
    for attempt in range(2):
        var slot = first if attempt == 0 else 1 - first
        var s = s0 if slot == 0 else s1
        if s < 0:
            continue
        var got = load_checkpoint(paths[slot], model)
        if got >= 0:
            return got
        model.reset()  # halb geladen -> zurücksetzen
    return 0


# ---------------------------------------------------------------
# 7) Sampling (DDPM) + ASCII-Ausgabe
# ---------------------------------------------------------------
def sample(mut model: Model, schedule: NoiseSchedule) -> List[Float32]:
    var x = randn_vec(IMG)
    for step in range(schedule.T):
        var t = schedule.T - 1 - step
        var beta = schedule.betas[t]
        var alpha = 1.0 - beta
        var ab = schedule.alpha_bar[t]
        var ab_prev = Float32(1.0)
        if t > 0:
            ab_prev = schedule.alpha_bar[t - 1]
        var x0_hat = model.forward(x, t)
        var c1 = sqrt(ab_prev) * beta / (1.0 - ab)
        var c2 = sqrt(alpha) * (1.0 - ab_prev) / (1.0 - ab)
        var sigma = sqrt(beta * (1.0 - ab_prev) / (1.0 - ab))
        for i in range(IMG):
            var p = x0_hat[i]
            if p > 1.0:
                p = 1.0
            if p < -1.0:
                p = -1.0
            var z = Float32(0.0)
            if t > 0:
                z = Float32(randn_float64())
            x[i] = c1 * p + c2 * x[i] + sigma * z
    return x^


def show(img: List[Float32]):
    for y in range(SIDE):
        var row = String()
        for x in range(SIDE):
            var v = img[y * SIDE + x]
            if v > 0.5:
                row += "#"
            elif v > -0.5:
                row += "+"
            else:
                row += "."
        print(row)
    print("")


# ---------------------------------------------------------------
# 8) Training
# ---------------------------------------------------------------
def main() raises:
    var schedule = NoiseSchedule(T=T_STEPS)
    var model = Model()

    var start_step = load_best(model)
    if start_step > 0:
        print("Checkpoint geladen, mache weiter bei Schritt", start_step)
    else:
        print("Kein gültiger Checkpoint gefunden, starte frisch")
    if start_step >= TOTAL_STEPS:
        print("Training ist schon fertig. Erhöhe TOTAL_STEPS, um weiterzutrainieren.")

    seed(start_step + 1)
    var lr = Float32(0.0003)
    var inv_batch = 1.0 / Float32(BATCH)
    var loss_acc = Float32(0.0)
    var loss_n = 0

    for step in range(start_step + 1, TOTAL_STEPS + 1):
        for _ in range(BATCH):
            var x0 = make_image()
            var t = Int(random_float64() * Float64(T_STEPS))
            if t >= T_STEPS:
                t = T_STEPS - 1
            var eps = randn_vec(IMG)
            var noisy = List[Float32](length=IMG, fill=0.0)
            add_noise(x0, t, schedule, noisy, eps)

            var pred = model.forward(noisy, t)

            var dout = List[Float32](length=IMG, fill=0.0)
            var loss = Float32(0.0)
            for i in range(IMG):
                var d = pred[i] - x0[i]  # Netz sagt das saubere Bild voraus
                loss += d * d
                dout[i] = 2.0 * d / Float32(IMG)
            loss_acc += loss / Float32(IMG)
            loss_n += 1
            model.backward(dout)

        apply_adam(model, lr, step, inv_batch)

        if step % LOG_EVERY == 0:
            print("Schritt", step, "| Loss", loss_acc / Float32(loss_n))
            loss_acc = 0.0
            loss_n = 0

        if step % CKPT_EVERY == 0:
            var slot = (step // CKPT_EVERY) % 2
            save_checkpoint(model, step, "ckpt28b_" + String(slot) + ".txt")
            print("  Checkpoint gespeichert (ckpt28b_" + String(slot) + ".txt)")

    print("Fertig. Hier ein paar erzeugte Bilder:")
    print("")
    for _ in range(10):
        show(sample(model, schedule))

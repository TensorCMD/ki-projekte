from std.math import sqrt, sin, cos, exp, log
from std.random import randn_float64, random_float64, seed

# ---------------------------------------------------------------
# Einstellungen
# ---------------------------------------------------------------
comptime IMG = 64          
comptime TEMB = 16         # Größe des Zeit-Embeddings
comptime IN = IMG + TEMB   # Eingabe des Netzes
comptime HID =516         # versteckte Neuronen
comptime T_STEPS = 200     # Diffusions-Zeitschritte
comptime BATCH = 16
comptime TOTAL_STEPS = 75000
comptime LOG_EVERY = 100
comptime CKPT_EVERY = 250  # TOTAL_STEPS sollte ein Vielfaches davon sein


# ---------------------------------------------------------------
# 1) Noise-Schedule (wie in der ersten Skizze)
# ---------------------------------------------------------------
struct NoiseSchedule:
    var T: Int
    var betas: List[Float32]
    var alpha_bar: List[Float32]

    def __init__(
        out self,
        T: Int,
        beta_start: Float32 = 1e-4,
        beta_end: Float32 = 0.02,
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
# 2) Trainingsdaten: einfache 8x8-Muster (Linien, Diagonale, Quadrat)
#    Werte: -1 = Hintergrund, +1 = Muster
# ---------------------------------------------------------------
def make_image() -> List[Float32]:
    var img = List[Float32](length=IMG, fill=-1.0)
    var kind = Int(random_float64() * 4.0)
    var pos = Int(random_float64() * 7.0)  # 0..6
    if kind == 0:
        for x in range(8):
            img[pos * 8 + x] = 1.0
    elif kind == 1:
        for y in range(8):
            img[y * 8 + pos] = 1.0
    elif kind == 2:
        for k in range(8):
            img[k * 8 + k] = 1.0
    else:
        for dy in range(2):
            for dx in range(2):
                img[(pos + dy) * 8 + (pos + dx)] = 1.0
    return img^


# ---------------------------------------------------------------
# 3) Parameter (Gewichte + Gradient + Adam-Zustand m, v)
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


# ---------------------------------------------------------------
# 4) Linear-Layer mit Forward und Backward (von Hand)
# ---------------------------------------------------------------
struct Linear:
    var n_in: Int
    var n_out: Int
    var W: Param
    var b: Param
    var x: List[Float32]  # gemerkte Eingabe für den Backward-Pass

    def __init__(out self, n_in: Int, n_out: Int):
        self.n_in = n_in
        self.n_out = n_out
        self.W = Param(n_in * n_out, sqrt(Float32(2.0) / Float32(n_in)))
        self.b = Param(n_out, 0.0)
        self.x = List[Float32](length=n_in, fill=0.0)

    def reset(mut self):
        self.W.randomize(sqrt(Float32(2.0) / Float32(self.n_in)))
        self.b.randomize(0.0)

    def forward(mut self, x: List[Float32]) -> List[Float32]:
        for i in range(self.n_in):
            self.x[i] = x[i]
        var y = List[Float32](length=self.n_out, fill=0.0)
        for o in range(self.n_out):
            var s = self.b.w[o]
            for i in range(self.n_in):
                s += self.W.w[o * self.n_in + i] * x[i]
            y[o] = s
        return y^

    def backward(mut self, dy: List[Float32]) -> List[Float32]:
        var dx = List[Float32](length=self.n_in, fill=0.0)
        for o in range(self.n_out):
            self.b.g[o] += dy[o]
            for i in range(self.n_in):
                self.W.g[o * self.n_in + i] += dy[o] * self.x[i]
                dx[i] += self.W.w[o * self.n_in + i] * dy[o]
        return dx^


def time_embedding(t: Int, mut inp: List[Float32]):
    var half = TEMB // 2
    for k in range(half):
        var freq = exp(-6.9078 * Float32(k) / Float32(half))
        var ang = Float32(t) * freq
        inp[IMG + 2 * k] = sin(ang)
        inp[IMG + 2 * k + 1] = cos(ang)


# ---------------------------------------------------------------
# 5) Modell: Bild + Zeit-Embedding -> 2 versteckte Schichten -> Rauschen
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

    def reset(mut self):
        self.l1.reset()
        self.l2.reset()
        self.l3.reset()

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
    adam_step(model.l1.W, lr, bc1, bc2, inv_batch)
    adam_step(model.l1.b, lr, bc1, bc2, inv_batch)
    adam_step(model.l2.W, lr, bc1, bc2, inv_batch)
    adam_step(model.l2.b, lr, bc1, bc2, inv_batch)
    adam_step(model.l3.W, lr, bc1, bc2, inv_batch)
    adam_step(model.l3.b, lr, bc1, bc2, inv_batch)


# ---------------------------------------------------------------
# 6) Checkpoints (Textdatei, zwei abwechselnde Dateien)
#
#    Format: Zeile 1 = Schritt, danach pro Parameter 3 Zeilen
#    (Gewichte, Adam m, Adam v), letzte Zeile = "END".
#    Wir schreiben abwechselnd ckpt_0.txt und ckpt_1.txt. Bricht das
#    Schreiben mitten drin ab, fehlt "END" -> die Datei gilt als
#    ungültig und die andere (ältere) wird geladen.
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


def param_text(p: Param) -> String:
    var s = tensor_line(p.w)
    s += tensor_line(p.m)
    s += tensor_line(p.v)
    return s^


def save_checkpoint(model: Model, step: Int, path: String) raises:
    var s = String(step)
    s += "\n"
    s += param_text(model.l1.W)
    s += param_text(model.l1.b)
    s += param_text(model.l2.W)
    s += param_text(model.l2.b)
    s += param_text(model.l3.W)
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


def load_param(mut p: Param, lines: List[String], mut idx: Int) raises -> Bool:
    if not parse_line(lines[idx], p.w):
        return False
    if not parse_line(lines[idx + 1], p.m):
        return False
    if not parse_line(lines[idx + 2], p.v):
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
        if not load_param(model.l1.W, lines, idx):
            return -1
        if not load_param(model.l1.b, lines, idx):
            return -1
        if not load_param(model.l2.W, lines, idx):
            return -1
        if not load_param(model.l2.b, lines, idx):
            return -1
        if not load_param(model.l3.W, lines, idx):
            return -1
        if not load_param(model.l3.b, lines, idx):
            return -1
        return step
    except:
        return -1


# Lädt den neuesten gültigen Checkpoint. Gibt den Schritt zurück (0 = frisch).
def load_best(mut model: Model) -> Int:
    var paths = List[String]()
    paths.append("ckpt_0.txt")
    paths.append("ckpt_1.txt")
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
        var eps_hat = model.forward(x, t)
        var z = randn_vec(IMG) if t > 0 else List[Float32](length=IMG, fill=0.0)
        for i in range(IMG):
            var mean = (x[i] - beta / sqrt(1.0 - ab) * eps_hat[i]) / sqrt(alpha)
            x[i] = mean + sqrt(beta) * z[i]
    return x^


def show(img: List[Float32]):
    for y in range(8):
        var row = String()
        for x in range(8):
            if img[y * 8 + x] > 0.0:
                row += "#"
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
    var lr = Float32(0.001)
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
                var d = pred[i] - eps[i]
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
            save_checkpoint(model, step, "ckpt_" + String(slot) + ".txt")
            print("  Checkpoint gespeichert (ckpt_" + String(slot) + ".txt)")

    print("Fertig. Hier ein paar erzeugte Bilder:")
    print("")
    for _ in range(10):
        show(sample(model, schedule))

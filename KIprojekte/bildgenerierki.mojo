from std.math import sqrt
from std.random import randn_float64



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
    mut eps: List[Float32],
):
    var ab = schedule.alpha_bar[t]
    var a = sqrt(ab)
    var b = sqrt(1.0 - ab)
    for i in range(len(x0)):
        noisy[i] = a * x0[i] + b * eps[i]



struct TinyModel:
    var size: Int

    def __init__(out self, size: Int):
        self.size = size

    def predict_noise(self, x_t: List[Float32], t: Int) -> List[Float32]:
        # TODO: echtes Netz (Linear/Conv-Layer, Zeit-Embedding, ...)
        var out = List[Float32]()
        for _ in range(self.size):
            out.append(0.0)
        return out^



def mse(a: List[Float32], b: List[Float32]) -> Float32:
    var s = Float32(0.0)
    for i in range(len(a)):
        var d = a[i] - b[i]
        s += d * d
    return s / Float32(len(a))



def sample(model: TinyModel, schedule: NoiseSchedule, size: Int) -> List[Float32]:
    var x = randn_vec(size)
    for step in range(schedule.T):
        var t = schedule.T - 1 - step
        var beta = schedule.betas[t]
        var alpha = 1.0 - beta
        var ab = schedule.alpha_bar[t]
        var eps_hat = model.predict_noise(x, t)
        var z = randn_vec(size) if t > 0 else List[Float32](length=size, fill=0.0)
        for i in range(size):
            var mean = (x[i] - beta / sqrt(1.0 - ab) * eps_hat[i]) / sqrt(alpha)
            x[i] = mean + sqrt(beta) * z[i]
    return x^


def main():
    comptime SIZE = 256 
    var schedule = NoiseSchedule(T=1000)
    var model = TinyModel(SIZE)

    
    var x0 = randn_vec(SIZE)

    
    var t = 500
    var eps = randn_vec(SIZE)
    var noisy = randn_vec(SIZE)
    add_noise(x0, t, schedule, noisy, eps)
    var eps_hat = model.predict_noise(noisy, t)
    print("loss:", mse(eps, eps_hat))

    # Sampling ausprobieren
    var img = sample(model, schedule, SIZE)
    print("sample[0..3]:", img[0], img[1], img[2])

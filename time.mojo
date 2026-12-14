from std.python import Python
def main() raises:
    var time = Python.import_module("time")

    var start = time.perf_counter()

    var erg = pow(50, 65537)

    var ende = time.perf_counter()
    print(erg)
    print(ende-start)
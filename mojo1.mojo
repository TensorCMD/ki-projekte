def term(n :Int)->Float64:
    var ret = (Float64(n) + 3.0) / (Float64(n) - 2.0) + (Float64(n) - 2.0) / (Float64(n) + 3.0)
    return ret
def main():
    var n = 1
    while term(n) != 25/6 and term(n) != 2:
        n += 1
    print(n)


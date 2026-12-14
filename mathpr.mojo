def main():
    def loesen(y :Int) -> Float64:
        var x = Float64(y)
        return (x + 3.0) / (x - 2.0) + (x - 2.0) / (x + 3.0)
        
    for n in range(100):
        var wert = loesen(n)

        
        if abs(wert - 25.0 / 6.0) < 0.00000001:
            print(n)
